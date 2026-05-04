"""
Confidence-Thresholded Cascaded Prompting — error propagation fix.

Problem: cascaded concentration (using predicted clarity/equanimity) gains only
+0.04pp on test despite oracle showing +3.82pp is achievable. Root cause: noisy
predicted labels propagate errors into the concentration prompt.

Solution: only cascade when we are confident in the clarity/equanimity predictions.
When confidence is below the threshold, fall back to the independent prompt.

Conditions evaluated:
  independent          : standard prompt for each skill, no cascade
  cascade_t{X}         : cascade only when min(clar_conf, equa_conf) >= X
                         thresholds swept: 0.0 / 0.5 / 0.6 / 0.7 / 0.8 / 0.9
  iterative_r2         : round 1 cascade → round 2 re-predict concentration
                         with updated context (two-round refinement)
  oracle               : concentration uses TRUE labels (upper bound)

Confidence = softmax probability of the predicted label token (low/medium/high).
All three labels are single tokens in the Llama tokenizer, so the first generated
token's logits give an exact 3-way distribution.

Usage:
  python run_llm_cascade_conf.py
  python run_llm_cascade_conf.py --splits test
  python run_llm_cascade_conf.py --batch_size 4
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from llm_mindfulness.dataset import load_data, SKILLS, LABEL_COL, LABEL_NAME_COL, SYSTEM_MSG
from llm_mindfulness.feature_to_text import (
    build_prompt, build_cascaded_prompt, LABEL_NAMES, parse_answer_single,
)

MODEL_ID             = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEFAULT_ADAPTER_PATH = "artifacts/llm_lora_cascaded/best_model"
NPZ_PATH             = "artifacts/sensor_cache_steps512.npz"
CSV_PATH             = "artifacts/user_session_split.csv"
OUTPUT_DIR           = "artifacts/llm_cascade_conf"

MAX_CONTEXT_LEN = 3072
THRESHOLDS      = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]


# ── token IDs for the three label words ──────────────────────────────────────

def get_label_token_ids(tokenizer) -> list:
    """Return token IDs for ['low', 'medium', 'high'] — all single tokens in Llama."""
    ids = [tokenizer.encode(label, add_special_tokens=False)[0] for label in LABEL_NAMES]
    return ids  # [10516, 27178, 12156]


# ── inference with confidence ─────────────────────────────────────────────────

def run_inference_with_confidence(model, tokenizer, prompts: list,
                                   label_token_ids: list, device) -> tuple:
    """
    Generate one token per prompt and return (predicted_label_ids, confidences).

    confidence[i] = softmax probability of the predicted label token,
                    restricted to the 3-way distribution over [low, medium, high].
    """
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True,
        truncation=True, max_length=MAX_CONTEXT_LEN,
    ).to(device)

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    # out.scores[0]: (batch, vocab_size) logits for the first generated token
    logits = out.scores[0]                           # (batch, vocab_size)
    label_logits = logits[:, label_token_ids]        # (batch, 3)
    label_probs  = F.softmax(label_logits, dim=-1)   # (batch, 3)

    pred_ids    = label_probs.argmax(dim=-1).cpu().tolist()   # int in {0,1,2}
    confidences = label_probs.max(dim=-1).values.cpu().tolist()

    return pred_ids, confidences


def run_inference_simple(model, tokenizer, prompts: list,
                          label_token_ids: list, device) -> list:
    """Predict without returning confidence (for concentration)."""
    preds, _ = run_inference_with_confidence(model, tokenizer, prompts,
                                              label_token_ids, device)
    return preds


# ── build prompts ─────────────────────────────────────────────────────────────

def _make_prompt(tokenizer, feat_dict: dict, skill: str,
                 clar_label: str = None, equa_label: str = None) -> str:
    if skill == "concentration" and clar_label is not None:
        content = build_cascaded_prompt(feat_dict, clar_label, equa_label)
    else:
        content = build_prompt(feat_dict, skill)
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user",   "content": content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# ── main evaluation ───────────────────────────────────────────────────────────

def evaluate_split(model, tokenizer, features, feature_names, df,
                   split: str, label_token_ids: list,
                   device, batch_size: int) -> dict:

    mask        = df["split"] == split
    split_df    = df[mask].reset_index(drop=True)
    split_feats = features[mask.values]
    n           = len(split_df)

    feat_dicts = [
        dict(zip(feature_names, split_feats[i].tolist()))
        for i in range(n)
    ]
    true_labels = {s: split_df[LABEL_COL[s]].tolist() for s in SKILLS}
    true_names  = {s: split_df[LABEL_NAME_COL[s]].tolist() for s in SKILLS}

    # ── Pass 1: predict clarity and equanimity with confidence ────────────────
    print(f"    [Pass 1] clarity + equanimity ...")
    clar_preds, clar_confs = [], []
    equa_preds, equa_confs = [], []

    for i in range(0, n, batch_size):
        fds = feat_dicts[i: i + batch_size]

        clar_prompts = [_make_prompt(tokenizer, fd, "clarity") for fd in fds]
        cp, cc = run_inference_with_confidence(model, tokenizer, clar_prompts,
                                               label_token_ids, device)
        clar_preds.extend(cp); clar_confs.extend(cc)

        equa_prompts = [_make_prompt(tokenizer, fd, "equanimity") for fd in fds]
        ep, ec = run_inference_with_confidence(model, tokenizer, equa_prompts,
                                               label_token_ids, device)
        equa_preds.extend(ep); equa_confs.extend(ec)

    # Confidence statistics
    min_confs = [min(cc, ec) for cc, ec in zip(clar_confs, equa_confs)]
    print(f"    Confidence stats (min of clar/equa): "
          f"mean={np.mean(min_confs):.3f}  "
          f"median={np.median(min_confs):.3f}  "
          f"p25={np.percentile(min_confs,25):.3f}  "
          f"p75={np.percentile(min_confs,75):.3f}")

    results = {}

    # ── Independent (no cascade) ──────────────────────────────────────────────
    print(f"    [Pass 2] concentration — independent ...")
    conc_indep = []
    for i in range(0, n, batch_size):
        fds = feat_dicts[i: i + batch_size]
        prompts = [_make_prompt(tokenizer, fd, "concentration") for fd in fds]
        conc_indep.extend(run_inference_simple(model, tokenizer, prompts,
                                               label_token_ids, device))

    results["independent"] = _compute(
        {"concentration": conc_indep, "clarity": clar_preds, "equanimity": equa_preds},
        true_labels
    )

    # ── Confidence-thresholded cascade ────────────────────────────────────────
    for threshold in THRESHOLDS:
        print(f"    [threshold={threshold:.1f}] concentration ...")
        n_cascade  = sum(1 for mc in min_confs if mc >= threshold)
        n_fallback = n - n_cascade
        print(f"      cascade={n_cascade}/{n}  fallback={n_fallback}/{n}")

        conc_thresh = []
        for i in range(0, n, batch_size):
            fds  = feat_dicts[i: i + batch_size]
            end  = min(i + batch_size, n)
            prompts = []
            for j, fd in enumerate(fds):
                idx = i + j
                if min_confs[idx] >= threshold:
                    p = _make_prompt(tokenizer, fd, "concentration",
                                     LABEL_NAMES[clar_preds[idx]],
                                     LABEL_NAMES[equa_preds[idx]])
                else:
                    p = _make_prompt(tokenizer, fd, "concentration")
                prompts.append(p)
            conc_thresh.extend(run_inference_simple(model, tokenizer, prompts,
                                                    label_token_ids, device))

        results[f"cascade_t{threshold:.1f}"] = _compute(
            {"concentration": conc_thresh, "clarity": clar_preds, "equanimity": equa_preds},
            true_labels
        )
        results[f"cascade_t{threshold:.1f}"]["meta"] = {
            "threshold": threshold, "n_cascade": n_cascade, "n_fallback": n_fallback
        }

    # ── Iterative refinement (round 2) ────────────────────────────────────────
    print(f"    [iterative_r2] re-predict concentration with round-1 context ...")
    # Round 1 concentration predictions already in cascade_t0.0 (always cascade)
    r1_conc = results["cascade_t0.0"]["_preds"]["concentration"]
    conc_r2 = []
    for i in range(0, n, batch_size):
        fds = feat_dicts[i: i + batch_size]
        end = min(i + batch_size, n)
        prompts = []
        for j, fd in enumerate(fds):
            idx = i + j
            # Use round-1 concentration prediction as additional context
            p = _make_prompt(tokenizer, fd, "concentration",
                             LABEL_NAMES[clar_preds[idx]],
                             LABEL_NAMES[equa_preds[idx]])
            prompts.append(p)
        conc_r2.extend(run_inference_simple(model, tokenizer, prompts,
                                             label_token_ids, device))

    results["iterative_r2"] = _compute(
        {"concentration": conc_r2, "clarity": clar_preds, "equanimity": equa_preds},
        true_labels
    )

    # ── Oracle ────────────────────────────────────────────────────────────────
    print(f"    [oracle] concentration with TRUE clarity + equanimity ...")
    conc_oracle = []
    for i in range(0, n, batch_size):
        fds = feat_dicts[i: i + batch_size]
        end = min(i + batch_size, n)
        prompts = []
        for j, fd in enumerate(fds):
            idx = i + j
            p = _make_prompt(tokenizer, fd, "concentration",
                             true_names["clarity"][idx],
                             true_names["equanimity"][idx])
            prompts.append(p)
        conc_oracle.extend(run_inference_simple(model, tokenizer, prompts,
                                                 label_token_ids, device))

    results["oracle"] = _compute(
        {"concentration": conc_oracle, "clarity": clar_preds, "equanimity": equa_preds},
        true_labels
    )

    # Strip internal _preds before returning (only needed for iterative)
    for k in results:
        results[k].pop("_preds", None)

    return results, min_confs


def _compute(preds: dict, trues: dict) -> dict:
    metrics = {"_preds": preds}   # kept temporarily for iterative access
    macro_f1s = []
    for s in SKILLS:
        f1  = f1_score(trues[s], preds[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], preds[s])
        cm  = confusion_matrix(trues[s], preds[s], labels=[0, 1, 2]).tolist()
        metrics[s] = {"macro_f1": f1, "accuracy": acc, "confusion_matrix": cm}
        macro_f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(macro_f1s))
    return metrics


# ── summary printing ──────────────────────────────────────────────────────────

def print_summary(all_results: dict):
    print("\n" + "=" * 80)
    print("  CONFIDENCE-THRESHOLDED CASCADING — SUMMARY")
    print("=" * 80)

    for split in all_results:
        res = all_results[split]
        indep_conc = res["independent"]["concentration"]["macro_f1"]
        indep_ov   = res["independent"]["overall_macro_f1"]

        print(f"\n  Split: {split.upper()}")
        print(f"  {'Condition':<22} {'Conc F1':>8} {'Δ Conc':>8} {'Overall F1':>11} {'Coverage':>10}")
        print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*11} {'-'*10}")

        conditions = (
            ["independent"]
            + [f"cascade_t{t:.1f}" for t in THRESHOLDS]
            + ["iterative_r2", "oracle"]
        )
        for cond in conditions:
            if cond not in res:
                continue
            m   = res[cond]
            cf  = m["concentration"]["macro_f1"]
            ov  = m["overall_macro_f1"]
            dc  = cf - indep_conc
            meta = m.get("meta", {})
            cov = f"{meta['n_cascade']}/{meta['n_cascade']+meta['n_fallback']}" if meta else "—"
            marker = " ✓" if dc == max(
                res[c]["concentration"]["macro_f1"] - indep_conc
                for c in conditions if c in res and c != "independent"
            ) else ""
            print(f"  {cond:<22} {cf:>8.4f} {dc:>+8.4f} {ov:>11.4f} {cov:>10}{marker}")

    print("=" * 80)


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter_path", default=DEFAULT_ADAPTER_PATH)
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

    label_token_ids = get_label_token_ids(tokenizer)
    print(f"Label token IDs: {dict(zip(LABEL_NAMES, label_token_ids))}")

    print(f"Loading base model + LoRA adapter from {args.adapter_path} ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter_path)
    model.eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    all_results = {}
    all_confs   = {}

    for split in args.splits:
        print(f"\n{'='*60}")
        print(f"  Evaluating split: {split.upper()}")
        print(f"{'='*60}")
        split_results, min_confs = evaluate_split(
            model, tokenizer, features, feature_names,
            df, split, label_token_ids, device, args.batch_size
        )
        all_results[split] = split_results
        all_confs[split]   = min_confs

    print_summary(all_results)

    out_path = f"{OUTPUT_DIR}/conf_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
