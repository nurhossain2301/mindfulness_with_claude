"""
In-context personalization for mindfulness prediction.

For each session to predict, retrieve the K most similar past sessions
from the SAME USER and prepend them as compact few-shot examples in the prompt.
No training required — uses the pre-trained global LoRA model.

Evaluation conditions:
  K=0  : global LoRA, no personalization (baseline)
  K=1  : 1 same-user example
  K=3  : 3 same-user examples  (primary)
  K=5  : 5 same-user examples
  K=3r : 3 random examples from OTHER users (ablation — tests whether
          improvement comes from same-user context vs. just more examples)

Retrieval: cosine similarity on normalized 74-feature vectors.
Selection: leave-one-out within user — current session excluded.

Usage:
  python run_llm_incontext.py
  python run_llm_incontext.py --k_values 0 1 3 5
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
    build_prompt, LABEL_NAMES, parse_answer_single, features_to_text
)
from llm_mindfulness.evaluate import print_metrics

MODEL_ID            = "meta-llama/Meta-Llama-3.1-8B-Instruct"
GLOBAL_ADAPTER_PATH = "artifacts/llm_lora/best_model"
NPZ_PATH            = "artifacts/sensor_cache_steps512.npz"
CSV_PATH            = "artifacts/user_session_split.csv"
OUTPUT_DIR          = "artifacts/llm_incontext"

MAX_CONTEXT_LEN = 3072   # inference-only: no backprop, so we can go longer
MAX_NEW_TOKENS  = 8


# ── compact example formatter (~80 tokens per example) ────────────────────────

def build_compact_example(feat_dict: dict, skill: str, label_name: str) -> str:
    """Summarise one past session in ~80 tokens for few-shot context."""
    g = feat_dict
    dur = int(g.get("session_time_seconds", 0))
    mins, secs = divmod(dur, 60)

    def _s(v, d=3):
        try: return f"{float(v):.{d}f}"
        except: return "N/A"

    pre_conc = int(g["pre_concentration"]) if not np.isnan(g["pre_concentration"]) else "?"
    pre_clar = int(g["pre_clarity"])       if not np.isnan(g["pre_clarity"])       else "?"
    pre_equa = int(g["pre_equanimity"])    if not np.isnan(g["pre_equanimity"])     else "?"

    lines = [
        f"Duration: {mins}m{secs}s | Pre: conc={pre_conc}, clar={pre_clar}, equa={pre_equa}",
        f"Accel: mag_mean={_s(g['accel_mag_mean'])} mag_std={_s(g['accel_mag_std'])} "
        f"x_mean={_s(g['accel_x_mean'])} y_mean={_s(g['accel_y_mean'])} z_mean={_s(g['accel_z_mean'])}",
        f"Gyro:  mag_mean={_s(g['gyro_mag_mean'])} mag_std={_s(g['gyro_mag_std'])} "
        f"x_rms={_s(g['gyro_x_rms'])} y_rms={_s(g['gyro_y_rms'])} z_rms={_s(g['gyro_z_rms'])}",
        f"→ {skill}: {label_name}",
    ]
    return "\n".join(lines)


def build_personalized_prompt(feat_dict: dict, skill: str,
                               examples: list[tuple]) -> str:
    """
    examples: list of (feat_dict, label_name) for past sessions.
    Builds: [PAST SESSIONS] block + [CURRENT SESSION] sensor text + [TASK].
    """
    parts = []

    if examples:
        parts.append("[PAST SESSIONS FROM THIS PARTICIPANT]")
        for idx, (ex_feat, ex_label) in enumerate(examples, 1):
            parts.append(f"\nExample {idx}:")
            parts.append(build_compact_example(ex_feat, skill, ex_label))
        parts.append("")

    parts.append("[CURRENT SESSION]")
    parts.append(features_to_text(feat_dict))

    from llm_mindfulness.feature_to_text import SKILL_DESCRIPTIONS
    desc = SKILL_DESCRIPTIONS[skill]
    parts.append(
        f"\n[TASK]\n"
        f"Based on the sensor data above and this participant's past sessions (if shown), "
        f"predict their post-session **{skill}** score ({desc}).\n"
        f"Answer with exactly one word — low, medium, or high:"
    )
    return "\n".join(parts)


# ── retrieval ─────────────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def retrieve_examples(current_idx: int, user_indices: list[int],
                      features: np.ndarray, df, feature_names: list,
                      skill: str, k: int) -> list[tuple]:
    """
    Return k (feat_dict, label_name) tuples for sessions most similar
    to current_idx, drawn from user_indices (excluding current_idx).
    """
    candidates = [i for i in user_indices if i != current_idx]
    if not candidates:
        return []
    k = min(k, len(candidates))
    sims = [cosine_sim(features[current_idx], features[c]) for c in candidates]
    top_k = sorted(zip(sims, candidates), reverse=True)[:k]
    examples = []
    for _, c_idx in top_k:
        fd = dict(zip(feature_names, features[c_idx].tolist()))
        label_name = df.iloc[c_idx][LABEL_NAME_COL[skill]]
        examples.append((fd, label_name))
    return examples


def retrieve_random_examples(current_idx: int, exclude_user_indices: list[int],
                              all_indices: list[int], features: np.ndarray,
                              df, feature_names: list, skill: str, k: int,
                              rng: np.random.Generator) -> list[tuple]:
    """Random examples from OTHER users (ablation condition)."""
    pool = [i for i in all_indices if i not in exclude_user_indices]
    if not pool:
        return []
    chosen = rng.choice(pool, size=min(k, len(pool)), replace=False)
    examples = []
    for c_idx in chosen:
        fd = dict(zip(feature_names, features[c_idx].tolist()))
        label_name = df.iloc[c_idx][LABEL_NAME_COL[skill]]
        examples.append((fd, label_name))
    return examples


# ── inference ─────────────────────────────────────────────────────────────────

def run_inference(model, tokenizer, prompts: list[str], device) -> list[int]:
    """Batch-generate single-word answers and parse them."""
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


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate_condition(model, tokenizer, features, feature_names, df,
                       split: str, k: int, use_random: bool,
                       device, batch_size: int = 6) -> dict:
    """
    Evaluate one K condition on val or test split.
    use_random=True uses cross-user random examples instead of same-user examples.
    """
    split_mask = df["split"] == split
    split_df   = df[split_mask].reset_index(drop=True)
    split_feats = features[split_mask.values]
    # Map original df index → local split index
    orig_indices = np.where(split_mask.values)[0]

    rng = np.random.default_rng(42)
    all_preds = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}

    for skill in SKILLS:
        prompts_batch, trues_batch = [], []

        for local_idx, (global_idx, row) in enumerate(
            zip(orig_indices, split_df.itertuples())
        ):
            uid = row.user_id
            feat_dict = dict(zip(feature_names, split_feats[local_idx].tolist()))

            if k == 0:
                examples = []
            elif use_random:
                user_globals = orig_indices[split_df["user_id"] == uid].tolist()
                examples = retrieve_random_examples(
                    global_idx, user_globals, orig_indices.tolist(),
                    features, df, feature_names, skill, k, rng,
                )
            else:
                user_globals = orig_indices[split_df["user_id"] == uid].tolist()
                examples = retrieve_examples(
                    global_idx, user_globals, features, df, feature_names, skill, k
                )

            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_personalized_prompt(
                    feat_dict, skill, examples
                )},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts_batch.append(prompt)
            trues_batch.append(int(getattr(row, f"{skill}_label")))

            if len(prompts_batch) == batch_size:
                all_preds[skill].extend(run_inference(model, tokenizer, prompts_batch, device))
                all_true[skill].extend(trues_batch)
                prompts_batch, trues_batch = [], []

        if prompts_batch:
            all_preds[skill].extend(run_inference(model, tokenizer, prompts_batch, device))
            all_true[skill].extend(trues_batch)

    # Compute metrics
    metrics = {}
    macro_f1s = []
    for s in SKILLS:
        f1  = f1_score(all_true[s], all_preds[s], average="macro", zero_division=0)
        acc = accuracy_score(all_true[s], all_preds[s])
        cm  = confusion_matrix(all_true[s], all_preds[s], labels=[0, 1, 2]).tolist()
        metrics[s] = {"macro_f1": f1, "accuracy": acc, "confusion_matrix": cm}
        macro_f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(macro_f1s))
    return metrics


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--k_values", nargs="+", type=int, default=[0, 1, 3, 5])
    p.add_argument("--ablation_random", action="store_true", default=True,
                   help="Also run K=3 with random cross-user examples (ablation)")
    return p.parse_args()


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base model + global LoRA adapter ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, GLOBAL_ADAPTER_PATH)
    model.eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    all_results = {}

    conditions = [(k, False) for k in args.k_values]
    if args.ablation_random and 3 in args.k_values:
        conditions.append((3, True))   # K=3 random ablation

    for k, use_random in conditions:
        label = f"K={k}_random" if use_random else f"K={k}"
        print(f"\n{'='*55}")
        print(f"  Condition: {label}")
        print(f"{'='*55}")

        cond_results = {}
        for split in ["val", "test"]:
            print(f"\n  [{split.upper()}]", flush=True)
            metrics = evaluate_condition(
                model, tokenizer, features, feature_names,
                df, split, k, use_random, device,
            )
            cond_results[split] = metrics
            print_metrics(metrics)

        all_results[label] = cond_results
        with open(f"{OUTPUT_DIR}/{label}_metrics.json", "w") as f:
            json.dump(cond_results, f, indent=2, default=str)

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  IN-CONTEXT PERSONALIZATION — SUMMARY")
    print("=" * 65)
    print(f"  {'Condition':<20} {'Val F1':>8} {'Test F1':>9}")
    print(f"  {'-'*20} {'-'*8} {'-'*9}")
    for label, res in all_results.items():
        val_f1  = res.get("val",  {}).get("overall_macro_f1", 0)
        test_f1 = res.get("test", {}).get("overall_macro_f1", 0)
        tag = "  ← baseline" if label == "K=0" else ""
        print(f"  {label:<20} {val_f1:>8.4f} {test_f1:>9.4f}{tag}")
    print("=" * 65)

    with open(f"{OUTPUT_DIR}/summary.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
