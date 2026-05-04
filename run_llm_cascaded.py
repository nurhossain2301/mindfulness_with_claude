"""
Cross-Skill Cascaded Prompting for mindfulness prediction.

Predicts concentration (hardest skill, F1=0.59) last, after injecting the
model's own predictions for clarity and equanimity as context.

Three conditions evaluated:
  independent  : each skill predicted independently (replicates K=0 baseline)
  cascaded     : clarity + equanimity predicted first, then concentration
                 uses those predicted labels as context
  oracle       : concentration uses the TRUE clarity + equanimity labels
                 (upper bound — shows max gain if cascade were perfect)

Ablation insight: gap between cascaded and oracle tells you how much error
propagation hurts; gap between oracle and independent shows the ceiling gain.

Usage:
  python run_llm_cascaded.py
  python run_llm_cascaded.py --splits val test
  python run_llm_cascaded.py --batch_size 4
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from llm_mindfulness.dataset import load_data, SKILLS, LABEL_COL, LABEL_NAME_COL, SYSTEM_MSG
from llm_mindfulness.feature_to_text import (
    build_prompt, LABEL_NAMES, parse_answer_single,
    features_to_text, SKILL_DESCRIPTIONS,
)
from llm_mindfulness.evaluate import print_metrics

MODEL_ID             = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEFAULT_ADAPTER_PATH = "artifacts/llm_lora_cascaded/best_model"
NPZ_PATH             = "artifacts/sensor_cache_steps512.npz"
CSV_PATH             = "artifacts/user_session_split.csv"
OUTPUT_DIR           = "artifacts/llm_cascaded"

MAX_CONTEXT_LEN = 3072
MAX_NEW_TOKENS  = 8

# Prediction order: easy skills first, concentration last
EASY_SKILLS   = ["clarity", "equanimity"]
TARGET_SKILL  = "concentration"


# ── cascaded prompt ───────────────────────────────────────────────────────────

def build_cascaded_prompt(feat_dict: dict,
                          clarity_pred: str,
                          equanimity_pred: str) -> str:
    """
    Build a concentration prompt that includes predicted clarity and equanimity
    as skill context, helping the model reason about correlated states.
    """
    sensor_text = features_to_text(feat_dict)
    desc = SKILL_DESCRIPTIONS[TARGET_SKILL]
    return (
        f"{sensor_text}\n\n"
        "[SKILL CONTEXT — other mindfulness scores predicted for this session]\n"
        f"  Clarity:    {clarity_pred}\n"
        f"  Equanimity: {equanimity_pred}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data and the predicted skill context above, "
        f"predict the participant's post-session **{TARGET_SKILL}** score "
        f"({desc}).\n"
        f"Answer with exactly one word — low, medium, or high:"
    )


# ── inference helpers ─────────────────────────────────────────────────────────

def run_inference(model, tokenizer, prompts: list, device) -> list:
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True,
        truncation=True, max_length=MAX_CONTEXT_LEN,
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, pad_token_id=tokenizer.eos_token_id,
        )
    inp_len = enc["input_ids"].shape[1]
    preds = []
    for i in range(len(prompts)):
        decoded = tokenizer.decode(out[i][inp_len:], skip_special_tokens=True)
        preds.append(parse_answer_single(decoded))
    return preds


def run_skill_inference(model, tokenizer, feat_dicts, skill, device, batch_size):
    """Run standard independent inference for one skill over all sessions."""
    preds = []
    for i in range(0, len(feat_dicts), batch_size):
        batch = feat_dicts[i: i + batch_size]
        prompts = []
        for fd in batch:
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_prompt(fd, skill)},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        preds.extend(run_inference(model, tokenizer, prompts, device))
    return preds


def run_cascaded_inference(model, tokenizer, feat_dicts,
                           clarity_labels, equanimity_labels,
                           device, batch_size):
    """
    Predict concentration using provided clarity + equanimity label names as context.
    clarity_labels / equanimity_labels: list of str ('low'/'medium'/'high').
    """
    preds = []
    for i in range(0, len(feat_dicts), batch_size):
        batch_fd  = feat_dicts[i: i + batch_size]
        batch_clar = clarity_labels[i: i + batch_size]
        batch_equa = equanimity_labels[i: i + batch_size]
        prompts = []
        for fd, clar, equa in zip(batch_fd, batch_clar, batch_equa):
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_cascaded_prompt(fd, clar, equa)},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        preds.extend(run_inference(model, tokenizer, prompts, device))
    return preds


# ── per-split evaluation ──────────────────────────────────────────────────────

def evaluate_split(model, tokenizer, features, feature_names, df,
                   split: str, device, batch_size: int) -> dict:
    mask        = df["split"] == split
    split_df    = df[mask].reset_index(drop=True)
    split_feats = features[mask.values]

    feat_dicts = [
        dict(zip(feature_names, split_feats[i].tolist()))
        for i in range(len(split_df))
    ]
    true_labels = {
        s: split_df[LABEL_COL[s]].tolist() for s in SKILLS
    }
    true_label_names = {
        s: split_df[LABEL_NAME_COL[s]].tolist() for s in SKILLS
    }

    results = {}

    # ── Pass 1: predict all skills independently ──────────────────────────────
    print(f"\n  [Pass 1 — independent inference on all 3 skills]")
    indep_preds = {}
    for skill in SKILLS:
        print(f"    {skill} ...", flush=True)
        indep_preds[skill] = run_skill_inference(
            model, tokenizer, feat_dicts, skill, device, batch_size
        )

    results["independent"] = _compute(indep_preds, true_labels)

    # ── Pass 2: cascaded — use predicted clarity/equanimity for concentration ─
    print(f"\n  [Pass 2 — cascaded concentration (using predicted context)]")
    pred_clar_names = [LABEL_NAMES[p] for p in indep_preds["clarity"]]
    pred_equa_names = [LABEL_NAMES[p] for p in indep_preds["equanimity"]]
    casc_conc_preds = run_cascaded_inference(
        model, tokenizer, feat_dicts,
        pred_clar_names, pred_equa_names,
        device, batch_size
    )
    cascaded_preds = {
        "clarity":       indep_preds["clarity"],
        "equanimity":    indep_preds["equanimity"],
        "concentration": casc_conc_preds,
    }
    results["cascaded"] = _compute(cascaded_preds, true_labels)

    # ── Pass 3: oracle — use TRUE clarity/equanimity for concentration ─────────
    print(f"\n  [Pass 3 — oracle concentration (using TRUE context, upper bound)]")
    oracle_conc_preds = run_cascaded_inference(
        model, tokenizer, feat_dicts,
        true_label_names["clarity"],
        true_label_names["equanimity"],
        device, batch_size
    )
    oracle_preds = {
        "clarity":       indep_preds["clarity"],
        "equanimity":    indep_preds["equanimity"],
        "concentration": oracle_conc_preds,
    }
    results["oracle"] = _compute(oracle_preds, true_labels)

    return results


def _compute(preds: dict, trues: dict) -> dict:
    metrics = {}
    macro_f1s = []
    for s in SKILLS:
        f1  = f1_score(trues[s], preds[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], preds[s])
        cm  = confusion_matrix(trues[s], preds[s], labels=[0, 1, 2]).tolist()
        metrics[s] = {"macro_f1": f1, "accuracy": acc, "confusion_matrix": cm}
        macro_f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(macro_f1s))
    return metrics


def print_condition_metrics(label: str, metrics: dict):
    print(f"\n  [{label}]")
    print(f"  {'='*50}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(f"  {'='*50}")
    for s in SKILLS:
        m = metrics[s]
        marker = " ← target" if s == TARGET_SKILL else ""
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}{marker}")
        for row_idx, row in enumerate(m["confusion_matrix"]):
            print(f"    [{LABEL_NAMES[row_idx]:6s}] {row}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter_path", default=DEFAULT_ADAPTER_PATH,
                   help="Path to LoRA adapter (default: cascaded-trained model)")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--batch_size", type=int, default=6)
    return p.parse_args()


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"Loading base model + LoRA adapter from {args.adapter_path} ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter_path)
    model.eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    all_results = {}

    for split in args.splits:
        print(f"\n{'='*60}")
        print(f"  Evaluating split: {split.upper()}")
        print(f"{'='*60}")
        split_results = evaluate_split(
            model, tokenizer, features, feature_names,
            df, split, device, args.batch_size
        )
        all_results[split] = split_results

        for cond in ["independent", "cascaded", "oracle"]:
            print_condition_metrics(cond.upper(), split_results[cond])

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  CROSS-SKILL CASCADING — SUMMARY")
    print("=" * 75)
    header = f"  {'Condition':<14} {'Split':<6}"
    for s in SKILLS:
        header += f"  {s[:7]:>7} F1"
    header += "  Overall F1"
    print(header)
    print(f"  {'-'*14} {'-'*6}" + "  " + "  ".join(["-"*9]*3) + "  " + "-"*10)

    for split in args.splits:
        for cond in ["independent", "cascaded", "oracle"]:
            m = all_results[split][cond]
            row = f"  {cond:<14} {split:<6}"
            for s in SKILLS:
                row += f"  {m[s]['macro_f1']:>9.4f}"
            row += f"  {m['overall_macro_f1']:>10.4f}"
            print(row)
        print()

    # Delta rows
    for split in args.splits:
        indep = all_results[split]["independent"]
        casc  = all_results[split]["cascaded"]
        orac  = all_results[split]["oracle"]
        print(f"  Delta cascaded-independent [{split}]:", end="")
        for s in SKILLS:
            d = casc[s]["macro_f1"] - indep[s]["macro_f1"]
            print(f"  {s[:7]:>7}={d:+.4f}", end="")
        print(f"  overall={casc['overall_macro_f1']-indep['overall_macro_f1']:+.4f}")

        print(f"  Delta oracle-independent   [{split}]:", end="")
        for s in SKILLS:
            d = orac[s]["macro_f1"] - indep[s]["macro_f1"]
            print(f"  {s[:7]:>7}={d:+.4f}", end="")
        print(f"  overall={orac['overall_macro_f1']-indep['overall_macro_f1']:+.4f}")
        print()

    print("=" * 75)

    out_path = f"{OUTPUT_DIR}/cascaded_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
