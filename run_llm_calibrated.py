"""
Per-user post-hoc calibration for mindfulness prediction.

Pipeline:
  1. Load global LoRA model (frozen).
  2. Run inference on TRAIN sessions → extract 3-class log-probabilities
     (log P(low), log P(medium), log P(high)) from the first generated token.
  3. For each user, fit a 3-class LogisticRegression on their training log-probs.
     Users with < MIN_SAMPLES examples fall back to the global model.
  4. At val/test time, get log-probs from the global model, then apply the
     user-specific calibrator (or global model for unseen users).
  5. Report per-skill macro F1 and compare against uncalibrated baseline.

Usage:
  python run_llm_calibrated.py
  python run_llm_calibrated.py --min_samples 6 --batch_size 8
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from llm_mindfulness.dataset import load_data, SKILLS, LABEL_COL, LABEL_NAME_COL, SYSTEM_MSG
from llm_mindfulness.feature_to_text import build_prompt, LABEL_NAMES
from llm_mindfulness.evaluate import print_metrics

MODEL_ID            = "meta-llama/Meta-Llama-3.1-8B-Instruct"
GLOBAL_ADAPTER_PATH = "artifacts/llm_lora/best_model"
NPZ_PATH            = "artifacts/sensor_cache_steps512.npz"
CSV_PATH            = "artifacts/user_session_split.csv"
OUTPUT_DIR          = "artifacts/llm_calibrated"
MAX_LENGTH          = 768
MAX_NEW_TOKENS      = 1   # only need first token for logits


# ── get label token IDs ───────────────────────────────────────────────────────

def get_label_token_ids(tokenizer):
    """Return token IDs for 'low', 'medium', 'high' (single-token each)."""
    ids = {}
    for name in LABEL_NAMES:
        toks = tokenizer.encode(name, add_special_tokens=False)
        # Use last token if multi-token (shouldn't happen for these words)
        ids[name] = toks[-1]
    return ids  # {"low": int, "medium": int, "high": int}


# ── batch inference returning log-probs ──────────────────────────────────────

def get_logprobs_batch(model, tokenizer, prompts, label_ids, device):
    """
    For each prompt, return a 3-element log-prob vector over [low, med, high].
    Shape: (len(prompts), 3)
    """
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True,
        truncation=True, max_length=MAX_LENGTH,
    ).to(device)

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )

    # scores[0]: logits at first new token, shape (batch, vocab)
    logits = out.scores[0].float()          # (B, V)
    label_tok_ids = [label_ids[n] for n in LABEL_NAMES]   # [low_id, med_id, hi_id]
    label_logits = logits[:, label_tok_ids]                # (B, 3)
    log_probs = F.log_softmax(label_logits, dim=-1)        # (B, 3)
    return log_probs.cpu().numpy()


# ── collect log-probs for a split ─────────────────────────────────────────────

def collect_logprobs(model, tokenizer, features, feature_names, df,
                     split, label_ids, device, batch_size):
    """
    Returns dict keyed by skill:
      {
        "logprobs":  np.ndarray (N, 3),
        "true":      list[int],
        "user_ids":  list[str],
        "argmax":    list[int],   # uncalibrated argmax predictions
      }
    """
    mask = df["split"] == split
    sdf  = df[mask].reset_index(drop=True)
    sfeat = features[mask.values]

    results = {s: {"logprobs": [], "true": [], "user_ids": [], "argmax": []}
               for s in SKILLS}

    for skill in SKILLS:
        print(f"  [{split.upper()}] {skill} ...", flush=True)
        prompts_batch, trues_batch, users_batch = [], [], []

        def flush(pb, tb, ub):
            lp = get_logprobs_batch(model, tokenizer, pb, label_ids, device)
            results[skill]["logprobs"].extend(lp.tolist())
            results[skill]["true"].extend(tb)
            results[skill]["user_ids"].extend(ub)
            results[skill]["argmax"].extend(lp.argmax(axis=1).tolist())

        for local_idx, row in enumerate(sdf.itertuples()):
            feat_dict = dict(zip(feature_names, sfeat[local_idx].tolist()))
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_prompt(feat_dict, skill)},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts_batch.append(prompt)
            trues_batch.append(int(getattr(row, f"{skill}_label")))
            users_batch.append(str(row.user_id))

            if len(prompts_batch) == batch_size:
                flush(prompts_batch, trues_batch, users_batch)
                prompts_batch, trues_batch, users_batch = [], [], []

        if prompts_batch:
            flush(prompts_batch, trues_batch, users_batch)

        results[skill]["logprobs"] = np.array(results[skill]["logprobs"])

    return results


# ── fit per-user calibrators ──────────────────────────────────────────────────

def fit_user_calibrators(train_results, min_samples):
    """
    For each (user, skill), fit a LogisticRegression on the 3-dim log-prob
    features.  Returns calibrators[skill][user_id] = fitted model or None.
    """
    calibrators = {s: {} for s in SKILLS}
    skipped = 0

    for skill in SKILLS:
        r = train_results[skill]
        lp       = r["logprobs"]    # (N_train, 3)
        true     = np.array(r["true"])
        user_ids = r["user_ids"]

        unique_users = sorted(set(user_ids))
        for uid in unique_users:
            idx = [i for i, u in enumerate(user_ids) if u == uid]
            X   = lp[idx]           # (n_user_sessions, 3)
            y   = true[idx]

            if len(idx) < min_samples or len(set(y)) < 2:
                calibrators[skill][uid] = None
                skipped += 1
                continue

            clf = LogisticRegression(
                max_iter=1000, C=1.0, solver="lbfgs", multi_class="multinomial"
            )
            clf.fit(X, y)
            calibrators[skill][uid] = clf

    total = sum(len(v) for v in calibrators.values())
    fitted = sum(1 for v in calibrators.values() for c in v.values() if c is not None)
    print(f"\n  Calibrators fitted: {fitted}/{total}  "
          f"(skipped {skipped} user-skill pairs with < {min_samples} samples or single class)")
    return calibrators


# ── apply calibration ─────────────────────────────────────────────────────────

def apply_calibration(logprobs, user_ids, calibrators_for_skill):
    """
    Returns calibrated predictions (list[int]).
    Falls back to argmax of log-probs for users without a calibrator.
    """
    preds = []
    fallback = 0
    for i, uid in enumerate(user_ids):
        clf = calibrators_for_skill.get(uid)
        if clf is None:
            preds.append(int(np.argmax(logprobs[i])))
            fallback += 1
        else:
            preds.append(int(clf.predict(logprobs[i:i+1])[0]))
    return preds, fallback


# ── evaluate ──────────────────────────────────────────────────────────────────

def compute_metrics_from_preds(preds, trues):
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


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--min_samples", type=int, default=6,
                   help="Minimum train sessions per user-skill to fit a calibrator")
    p.add_argument("--batch_size", type=int, default=6)
    return p.parse_args()


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    label_ids = get_label_token_ids(tokenizer)
    print(f"Label token IDs: {label_ids}")

    print("Loading base model + global LoRA adapter ...")
    base  = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, GLOBAL_ADAPTER_PATH)
    model.eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    # ── Step 1: collect log-probs on train split ───────────────────────────
    print("\n" + "="*60)
    print("  Step 1: Collecting training log-probs ...")
    print("="*60)
    train_results = collect_logprobs(
        model, tokenizer, features, feature_names, df,
        "train", label_ids, device, args.batch_size,
    )

    # ── Step 2: fit per-user calibrators ──────────────────────────────────
    print("\n" + "="*60)
    print(f"  Step 2: Fitting per-user calibrators  (min_samples={args.min_samples}) ...")
    print("="*60)
    calibrators = fit_user_calibrators(train_results, args.min_samples)

    # ── Step 3: evaluate val + test ───────────────────────────────────────
    all_results = {}
    for split in ["val", "test"]:
        print("\n" + "="*60)
        print(f"  Step 3: Evaluating [{split.upper()}] ...")
        print("="*60)
        eval_results = collect_logprobs(
            model, tokenizer, features, feature_names, df,
            split, label_ids, device, args.batch_size,
        )

        # Uncalibrated (global model argmax)
        uncal_preds = {s: eval_results[s]["argmax"] for s in SKILLS}
        uncal_true  = {s: eval_results[s]["true"]   for s in SKILLS}
        uncal_metrics = compute_metrics_from_preds(uncal_preds, uncal_true)

        # Calibrated
        cal_preds = {}
        total_fallback = 0
        for skill in SKILLS:
            r = eval_results[skill]
            preds, fb = apply_calibration(
                r["logprobs"], r["user_ids"], calibrators[skill]
            )
            cal_preds[skill] = preds
            total_fallback += fb

        cal_metrics = compute_metrics_from_preds(cal_preds, uncal_true)

        print(f"\n  [UNCALIBRATED — global model]")
        print_metrics(uncal_metrics)
        print(f"\n  [CALIBRATED — per-user logistic recalibration]  "
              f"(fallback on {total_fallback} predictions)")
        print_metrics(cal_metrics)

        delta = cal_metrics["overall_macro_f1"] - uncal_metrics["overall_macro_f1"]
        print(f"  Delta (calibrated − uncalibrated): {delta:+.4f}")

        all_results[split] = {
            "uncalibrated": uncal_metrics,
            "calibrated":   cal_metrics,
            "delta":        delta,
        }
        with open(f"{OUTPUT_DIR}/{split}_metrics.json", "w") as f:
            json.dump(all_results[split], f, indent=2, default=str)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  PER-USER CALIBRATION — SUMMARY")
    print("="*65)
    print(f"  {'Condition':<30} {'Val F1':>8} {'Test F1':>9}")
    print(f"  {'-'*30} {'-'*8} {'-'*9}")
    for label, key in [("Uncalibrated (global LoRA)", "uncalibrated"),
                        ("Calibrated (per-user LR)",  "calibrated")]:
        vf = all_results["val"][key]["overall_macro_f1"]
        tf = all_results["test"][key]["overall_macro_f1"]
        print(f"  {label:<30} {vf:>8.4f} {tf:>9.4f}")
    print("="*65)

    with open(f"{OUTPUT_DIR}/summary.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
