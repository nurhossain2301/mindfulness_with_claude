"""
Temporal-aware in-context retrieval using the skill-specific LoRA model (best model).

Replaces pure cosine similarity with recency-weighted similarity:
    score(i) = cosine_similarity(i) * exp(-lambda * sessions_ago(i))

where sessions_ago(i) = current_session_rank - candidate_session_rank,
using row order within each user as a chronological proxy (no explicit timestamps).

Only sessions that occurred BEFORE the current session are considered as candidates.

Conditions evaluated (K=3 fixed, all same-user):
    lambda=0.0  : pure cosine (baseline, reproduces K=3 same-user result)
    lambda=0.1  : gentle recency weighting
    lambda=0.3  : moderate recency weighting
    lambda=0.5  : strong recency weighting
    lambda=1.0  : very strong recency weighting
    recency_only: always pick the K most recent past sessions (lambda=inf)

Usage:
    python run_llm_temporal_retrieval.py
    python run_llm_temporal_retrieval.py --lambdas 0.0 0.3 1.0
    python run_llm_temporal_retrieval.py --k 3 --batch_size 4
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from llm_mindfulness.dataset import load_data, SKILLS, LABEL_NAME_COL, SYSTEM_MSG
from llm_mindfulness.feature_to_text import (
    build_prompt, LABEL_NAMES, parse_answer_single, features_to_text, SKILL_DESCRIPTIONS
)
from llm_mindfulness.evaluate import compute_metrics, print_metrics

MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
SS_MODEL   = "artifacts/llm_lora_skill_specific/best_model"
NPZ_PATH   = "artifacts/sensor_cache_steps512.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
OUTPUT_DIR = "artifacts/llm_temporal_retrieval"

MAX_CONTEXT_LEN = 3072
MAX_NEW_TOKENS  = 8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lambdas",    nargs="+", type=float,
                   default=[0.0, 0.1, 0.3, 0.5, 1.0])
    p.add_argument("--recency_only", action="store_true", default=True,
                   help="Also run K most-recent-only condition (lambda=inf)")
    p.add_argument("--k",          type=int, default=3)
    p.add_argument("--batch_size", type=int, default=6)
    return p.parse_args()


# ── compact example formatter (reused from run_llm_incontext.py) ─────────────

def build_compact_example(feat_dict: dict, skill: str, label_name: str) -> str:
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


def build_personalized_prompt(feat_dict: dict, skill: str, examples: list) -> str:
    parts = []
    if examples:
        parts.append("[PAST SESSIONS FROM THIS PARTICIPANT]")
        for idx, (ex_feat, ex_label) in enumerate(examples, 1):
            parts.append(f"\nExample {idx}:")
            parts.append(build_compact_example(ex_feat, skill, ex_label))
        parts.append("")
    parts.append("[CURRENT SESSION]")
    parts.append(features_to_text(feat_dict))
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


def retrieve_temporal(current_idx: int, current_rank: int,
                      user_indices: list, user_ranks: dict,
                      features: np.ndarray, df,
                      feature_names: list, skill: str,
                      k: int, lam: float,
                      recency_only: bool = False) -> list:
    """
    Return k (feat_dict, label_name) tuples from past sessions only
    (sessions_ago > 0), ranked by:
        recency_only=False: cosine_sim * exp(-lam * sessions_ago)
        recency_only=True : most recent k sessions (lam ignored)
    """
    # Only use sessions that occurred BEFORE the current one
    candidates = [i for i in user_indices
                  if i != current_idx and user_ranks[i] < current_rank]
    if not candidates:
        return []
    k = min(k, len(candidates))

    if recency_only:
        # Pick the k most recent sessions
        top_k = sorted(candidates, key=lambda i: user_ranks[i], reverse=True)[:k]
        top_k = [(0.0, i) for i in top_k]
    else:
        scores = []
        for c in candidates:
            sessions_ago = current_rank - user_ranks[c]
            sim   = cosine_sim(features[current_idx], features[c])
            score = sim * np.exp(-lam * sessions_ago)
            scores.append((score, c))
        top_k = sorted(scores, reverse=True)[:k]

    examples = []
    for _, c_idx in top_k:
        fd = dict(zip(feature_names, features[c_idx].tolist()))
        label_name = df.iloc[c_idx][LABEL_NAME_COL[skill]]
        examples.append((fd, label_name))
    return examples


# ── inference ─────────────────────────────────────────────────────────────────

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
    return [
        parse_answer_single(tokenizer.decode(out[i][inp_len:], skip_special_tokens=True))
        for i in range(len(prompts))
    ]


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate_condition(model, tokenizer, features, feature_names, df,
                       split: str, k: int, lam: float,
                       recency_only: bool, device, batch_size: int) -> dict:

    split_mask  = df["split"] == split
    split_df    = df[split_mask].reset_index(drop=True)
    split_feats = features[split_mask.values]
    orig_indices = np.where(split_mask.values)[0]

    # Compute session rank within each user (row order = chronological proxy)
    user_ranks = {}
    for uid in split_df["user_id"].unique():
        user_local = split_df[split_df["user_id"] == uid].index.tolist()
        for rank, local_idx in enumerate(user_local):
            global_idx = orig_indices[local_idx]
            user_ranks[global_idx] = rank

    all_preds = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}

    for skill in SKILLS:
        prompts_batch, trues_batch = [], []

        for local_idx, (global_idx, row) in enumerate(
            zip(orig_indices, split_df.itertuples())
        ):
            uid = row.user_id
            feat_dict = dict(zip(feature_names, split_feats[local_idx].tolist()))
            current_rank = user_ranks[global_idx]

            user_globals = orig_indices[
                split_df["user_id"] == uid
            ].tolist()

            examples = retrieve_temporal(
                global_idx, current_rank, user_globals, user_ranks,
                features, df, feature_names, skill, k, lam, recency_only,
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
                all_preds[skill].extend(
                    run_inference(model, tokenizer, prompts_batch, device)
                )
                all_true[skill].extend(trues_batch)
                prompts_batch, trues_batch = [], []

        if prompts_batch:
            all_preds[skill].extend(
                run_inference(model, tokenizer, prompts_batch, device)
            )
            all_true[skill].extend(trues_batch)

    return compute_metrics(all_preds, all_true)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(SS_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"Loading base model + skill-specific LoRA adapter from {SS_MODEL} ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, SS_MODEL)
    model.eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    conditions = [(lam, False) for lam in args.lambdas]
    if args.recency_only:
        conditions.append((None, True))

    all_results = {}

    for lam, recency_only in conditions:
        label = "recency_only" if recency_only else f"lambda={lam}"
        print(f"\n{'='*60}")
        print(f"  K={args.k} | {label}")
        print(f"{'='*60}")

        cond_results = {}
        for split in ["val", "test"]:
            print(f"\n  [{split.upper()}]", flush=True)
            metrics = evaluate_condition(
                model, tokenizer, features, feature_names, df,
                split, args.k, lam if not recency_only else 0.0,
                recency_only, device, args.batch_size,
            )
            cond_results[split] = metrics
            print_metrics(metrics)

        all_results[label] = cond_results
        fname = label.replace("=", "").replace(".", "p")
        with open(f"{OUTPUT_DIR}/{fname}_metrics.json", "w") as f:
            json.dump(cond_results, f, indent=2, default=str)

    # Summary table
    print(f"\n{'='*70}")
    print(f"  TEMPORAL RETRIEVAL SUMMARY (K={args.k}, skill-specific model)")
    print(f"{'='*70}")
    print(f"  {'Condition':<20} {'Val F1':>8} {'Val Conc':>9} {'Test F1':>9} {'Test Conc':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*9} {'-'*9} {'-'*10}")
    for label, res in all_results.items():
        vf  = res.get("val",  {}).get("overall_macro_f1", 0)
        vc  = res.get("val",  {}).get("concentration", {}).get("macro_f1", 0)
        tf  = res.get("test", {}).get("overall_macro_f1", 0)
        tc  = res.get("test", {}).get("concentration", {}).get("macro_f1", 0)
        print(f"  {label:<20} {vf:>8.4f} {vc:>9.4f} {tf:>9.4f} {tc:>10.4f}")
    print(f"{'='*70}")

    with open(f"{OUTPUT_DIR}/summary.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
