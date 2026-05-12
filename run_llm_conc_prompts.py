"""
LLM CoT prompt re-engineering, *concentration only*.

Concentration is the LLM-side bottleneck on the hybrid leaderboard:
  hybrid (Exp 19+27) = (LLM_conc + LLM_clar + SSL-LP_equan) / 3
                     = (0.6066 + 0.7050 + 0.6822) / 3 = 0.6646

Clarity (0.7050) and equanimity (0.6822) are near-saturated within their respective
models. Only concentration is movable LLM-side.

This script runs the skill-specific LoRA model with several concentration-specific
CoT prompts and compares concentration F1 to:
  - generic CoT (Exp 12 baseline):       conc = 0.6066
  - skill-CoT NEW (Exp 13, per-skill best): conc = 0.6125

Tested variants:
  - cascade  : cross-skill cascaded reasoning (clarity, equan first, then conc)
               — leverages Exp 6 oracle cascading finding (+3.82 pp from oracle context)
  - anchor   : pre-score-anchored decision rule with explicit shift conditions
               — leverages "pre-score is strongest predictor" finding

Usage:
  python run_llm_conc_prompts.py
  python run_llm_conc_prompts.py --variants cascade
"""

import argparse
import json
import os
from pathlib import Path

import torch
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from llm_mindfulness.dataset         import MindfulnessLLMDataset, load_data, SYSTEM_MSG
from llm_mindfulness.feature_to_text import (
    build_cot_conc_variant, parse_cot_answer, _COT_CONC_VARIANTS,
)

NPZ_PATH_DEFAULT = "artifacts/sensor_cache_steps512.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
SS_MODEL   = "artifacts/llm_lora_skill_specific/best_model"
OUTPUT_DIR = "artifacts/llm_conc_prompts"

REFERENCES = {
    "generic_cot_test_conc":   0.6066,
    "skill_cot_new_test_conc": 0.6125,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", type=str, nargs="+",
                   default=list(_COT_CONC_VARIANTS.keys()),
                   help="Which concentration prompt variants to test")
    p.add_argument("--splits",   type=str, nargs="+", default=["val", "test"])
    p.add_argument("--batch_size",     type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=180)
    p.add_argument("--max_length",     type=int, default=1400,
                   help="Prompt tokenizer max_length. 1024 is too short for the "
                        "augmented (98-feature) prompt; default 1400 covers both.")
    p.add_argument("--output_dir",     type=str, default=OUTPUT_DIR)
    p.add_argument("--npz_path",       type=str, default=NPZ_PATH_DEFAULT,
                   help="Path to the feature NPZ cache. Use "
                        "artifacts/sensor_cache_steps512_temporal.npz to include "
                        "the 24 temporal-stability features (Exp 29).")
    return p.parse_args()


@torch.no_grad()
def generate_conc_predictions(model, tokenizer, dataset, device, variant: str,
                              batch_size=4, max_new_tokens=180, max_length=1400):
    """
    Inference only over concentration-skill entries in the dataset.
    Returns (preds: list[int], trues: list[int], sample_outputs: list[str]).
    """
    model.eval()
    # Filter to concentration-only entries
    conc_indices = [i for i, (_, skill) in enumerate(dataset.index)
                    if skill == "concentration"]
    preds, trues, samples = [], [], []

    for i in range(0, len(conc_indices), batch_size):
        batch_indices = conc_indices[i: i + batch_size]
        prompts, batch_trues = [], []
        for idx in batch_indices:
            sess_idx, _ = dataset.index[idx]
            row = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names,
                                 dataset.features[sess_idx].tolist()))
            user_content = build_cot_conc_variant(feat_dict, variant)
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": user_content},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            ))
            batch_trues.append(int(row["concentration_label"]))

        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length).to(device)
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        input_len = enc["input_ids"].shape[1]
        for j in range(len(batch_indices)):
            decoded = tokenizer.decode(out[j][input_len:], skip_special_tokens=True)
            preds.append(parse_cot_answer(decoded))
            trues.append(batch_trues[j])
            if len(samples) < 3:   # keep a few raw outputs for sanity checking
                samples.append(decoded)
    return preds, trues, samples


def metrics(preds, trues):
    f1  = f1_score(trues, preds, average="macro", zero_division=0)
    acc = accuracy_score(trues, preds)
    cm  = confusion_matrix(trues, preds, labels=[0, 1, 2])
    return {"macro_f1": float(f1), "accuracy": float(acc),
            "confusion_matrix": cm.tolist()}


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from {SS_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(SS_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base model (FP16) ...")
    base  = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto",
    )
    print("Loading skill-specific LoRA adapter ...")
    model = PeftModel.from_pretrained(base, SS_MODEL).eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(args.npz_path, CSV_PATH)
    print(f"Loaded features from: {args.npz_path}  ({features.shape[1]} features)")

    all_results = {}
    for variant in args.variants:
        all_results[variant] = {}
        print(f"\n{'#'*60}\n# Variant: {variant}\n{'#'*60}")
        for split in args.splits:
            ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                       split=split, max_length=1024)
            print(f"\n[{split.upper()}]  variant={variant}  N(conc)={ds.df.shape[0]}")
            preds, trues, samples = generate_conc_predictions(
                model, tokenizer, ds, device, variant,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                max_length=args.max_length,
            )
            m = metrics(preds, trues)
            print(f"  conc F1 = {m['macro_f1']:.4f}   acc = {m['accuracy']:.4f}")
            print(f"  confusion: low={m['confusion_matrix'][0]}  "
                  f"med={m['confusion_matrix'][1]}  high={m['confusion_matrix'][2]}")
            all_results[variant][split] = {
                "metrics": m, "preds": preds, "trues": trues,
                "sample_outputs": samples[:3],
            }
            with open(f"{args.output_dir}/{split}_{variant}.json", "w") as f:
                json.dump(all_results[variant][split], f, indent=2)

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nSUMMARY  —  Concentration F1 by prompt variant\n{'='*60}")
    print(f"  {'variant':12s}  {'val':>8s}   {'test':>8s}   Δ vs skill-CoT NEW")
    for variant in args.variants:
        v_val  = all_results[variant].get("val",  {}).get("metrics", {}).get("macro_f1")
        v_test = all_results[variant].get("test", {}).get("metrics", {}).get("macro_f1")
        d_test = (v_test - REFERENCES["skill_cot_new_test_conc"]) if v_test is not None else None
        print(f"  {variant:12s}  "
              f"{f'{v_val:.4f}' if v_val is not None else '   -    ':>8s}   "
              f"{f'{v_test:.4f}' if v_test is not None else '   -    ':>8s}   "
              f"{f'{d_test:+.4f}' if d_test is not None else '       -'}")
    print(f"  {'(ref) generic_cot':>12s}  {'-':>8s}   {REFERENCES['generic_cot_test_conc']:.4f}")
    print(f"  {'(ref) skill_cot_new':>12s}  {'-':>8s}   {REFERENCES['skill_cot_new_test_conc']:.4f}")
    print("="*60)

    # ── Hybrid projection ──────────────────────────────────────────────────────
    print("\nProjected hybrid (LLM_conc + LLM_clar=0.7050 + SSL-LP_equan=0.6822)/3:")
    print(f"  current best: {(0.6066 + 0.7050 + 0.6822)/3:.4f}  (generic CoT conc)")
    print(f"  using skill_cot_new (cached): {(0.6125 + 0.7050 + 0.6822)/3:.4f}")
    for variant in args.variants:
        v_test = all_results[variant].get("test", {}).get("metrics", {}).get("macro_f1")
        if v_test is not None:
            print(f"  using {variant}: {(v_test + 0.7050 + 0.6822)/3:.4f}")

    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump({"results": all_results, "references": REFERENCES,
                   "args": vars(args)}, f, indent=2)
    print(f"\nSaved: {args.output_dir}/")


if __name__ == "__main__":
    main()
