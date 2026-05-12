"""
Hybrid fusion: LLM (skill-specific LoRA) + 100Hz hierarchical encoder.

Option 1  skill_select  — LLM CoT preds for conc+clarity; 100Hz baseline for equanimity
Option 2  logit_avg     — average per-class probs: LLM first-token + 100Hz softmax
Option 3  attn_inject   — inject 100Hz window-attention summary into LLM CoT prompt (zero-shot)

All three options run on val + test.  Results saved to artifacts/hybrid_fusion/.

Usage:
    python run_hybrid_fusion.py
    python run_hybrid_fusion.py --option 1         # single option
    python run_hybrid_fusion.py --batch_size 6
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from imu_encoder.model_100hz    import HierarchicalIMU
from imu_encoder.dataset_100hz  import IMU100HzDataset, load_100hz_data
from imu_encoder.dataset        import SKILLS
from llm_mindfulness.dataset    import MindfulnessLLMDataset, load_data, SYSTEM_MSG
from llm_mindfulness.feature_to_text import (
    LABEL_NAMES, build_prompt, build_cot_prompt, parse_cot_answer,
)

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FEAT   = "artifacts/sensor_cache_steps512.npz"
NPZ_100HZ  = "artifacts/imu_session_100hz.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
SS_MODEL   = "artifacts/llm_lora_skill_specific/best_model"
IMU_CKPT   = "artifacts/imu_encoder_100hz/best_model.pt"  # baseline: equanimity=0.6751
OUTPUT_DIR = "artifacts/hybrid_fusion"

LABEL_NAMES_LIST = ["low", "medium", "high"]


# ── Helpers ─────────────────────────────────────────────────────────────────

def get_label_token_ids(tokenizer):
    """Scan vocab for tokens that cleanly represent each label word."""
    vocab = tokenizer.get_vocab()
    ids = {label: [] for label in LABEL_NAMES_LIST}
    for tok_str, tok_id in vocab.items():
        clean = tok_str.strip().lower().replace("▁", "").replace("Ġ", "")
        for label in ids:
            if clean == label:
                ids[label].append(tok_id)
    # Fallback: direct encode
    for label in ids:
        if not ids[label]:
            fallback = tokenizer.encode(label, add_special_tokens=False)
            if fallback:
                ids[label] = [fallback[-1]]
    return ids


def compute_metrics(preds: dict, trues: dict) -> dict:
    metrics, f1s = {}, []
    for s in SKILLS:
        f1  = f1_score(trues[s], preds[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], preds[s])
        cm  = confusion_matrix(trues[s], preds[s], labels=[0, 1, 2])
        metrics[s] = {"macro_f1": float(f1), "accuracy": float(acc),
                      "confusion_matrix": cm.tolist()}
        f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(f1s))
    return metrics


def print_metrics(metrics: dict, tag: str = ""):
    bar = "=" * 58
    print(f"\n{bar}")
    if tag:
        print(f"  {tag}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(bar)
    for s in SKILLS:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
    print(bar)


# ── 100Hz encoder inference ──────────────────────────────────────────────────

@torch.no_grad()
def collect_imu_probs(model, loader, device):
    """Returns {skill: (N,3) softmax probs}, {skill: [true int labels]}."""
    probs = {s: [] for s in SKILLS}
    trues = {s: [] for s in SKILLS}
    for batch in loader:
        x   = batch["x_raw"].to(device)
        pre = batch["pre"].to(device)
        msk = batch["mask"].to(device)
        logits = model(x, pre, msk)
        for s in SKILLS:
            probs[s].append(F.softmax(logits[s], dim=-1).cpu().numpy())
            trues[s].extend(batch["labels"][s])
    return {s: np.concatenate(probs[s]) for s in SKILLS}, trues


@torch.no_grad()
def collect_imu_attn(model, loader, device):
    """Returns attention weights (N, N_WIN) and probs alongside trues."""
    probs, trues, all_attn = {s: [] for s in SKILLS}, {s: [] for s in SKILLS}, []

    def hook_fn(module, inp, _out):
        windows = inp[0]                                       # (B, N_WIN, D)
        scores  = module.score(windows)                        # (B, N_WIN, 1)
        weights = torch.softmax(scores, dim=1).squeeze(-1)     # (B, N_WIN)
        all_attn.append(weights.detach().cpu().numpy())

    handle = model.aggregator.register_forward_hook(hook_fn)
    try:
        for batch in loader:
            x   = batch["x_raw"].to(device)
            pre = batch["pre"].to(device)
            msk = batch["mask"].to(device)
            logits = model(x, pre, msk)
            for s in SKILLS:
                probs[s].append(F.softmax(logits[s], dim=-1).cpu().numpy())
                trues[s].extend(batch["labels"][s])
    finally:
        handle.remove()

    return (
        {s: np.concatenate(probs[s]) for s in SKILLS},
        trues,
        np.concatenate(all_attn),   # (N, N_WIN)
    )


# ── Attention summary formatter ──────────────────────────────────────────────

def attn_to_text(weights: np.ndarray, n_win: int = 96, win_secs: float = 5.0) -> str:
    """
    Summarise per-window attention weights as a compact text block.
    weights: (N_WIN,) softmax-normalised attention scores
    """
    n3 = n_win // 3
    early = weights[:n3].sum()
    mid   = weights[n3:2*n3].sum()
    late  = weights[2*n3:].sum()

    peak_win  = int(weights.argmax())
    peak_sec  = int(peak_win * win_secs)
    attn_std  = float(weights.std())

    # Shannon entropy normalised to [0, 1]
    eps = 1e-10
    entropy = float(-np.sum(weights * np.log(weights + eps)))
    max_ent = float(np.log(n_win))
    norm_ent = entropy / max_ent

    if norm_ent > 0.85:
        spread_desc = "diffuse (attention spread evenly across session)"
    elif norm_ent > 0.65:
        spread_desc = "moderate (attention spread across session)"
    else:
        spread_desc = "focused (attention concentrated in specific moments)"

    lines = [
        "[TEMPORAL PATTERN — 5-second window importance from deep encoder]",
        f"Session thirds: early={early:.3f} | mid={mid:.3f} | late={late:.3f}",
        f"Peak window: {peak_win}/{n_win} (~{peak_sec}s) | Spread: {attn_std:.4f} std",
        f"Attention distribution: {spread_desc}",
    ]
    return "\n".join(lines)


# ── LLM inference helpers ────────────────────────────────────────────────────

@torch.no_grad()
def collect_llm_cot_preds(model, tokenizer, dataset, device, batch_size=4,
                           max_new_tokens=150, attn_summaries=None):
    """
    CoT inference.  If attn_summaries is given (list of per-session strings),
    the text is prepended to the user prompt for Option 3.
    Returns {skill: [int pred]}, {skill: [int true]}.
    """
    all_preds = {s: [] for s in SKILLS}
    all_trues = {s: [] for s in SKILLS}

    for i in range(0, len(dataset), batch_size):
        indices = list(range(i, min(i + batch_size, len(dataset))))
        prompts, trues_b, skills_b = [], [], []

        for idx in indices:
            sess_idx, skill = dataset.index[idx]
            row       = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names,
                                 dataset.features[sess_idx].tolist()))

            user_content = build_cot_prompt(feat_dict, skill)
            if attn_summaries is not None:
                user_content = attn_summaries[sess_idx] + "\n\n" + user_content

            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": user_content},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ))
            trues_b.append(int(row[f"{skill}_label"]))
            skills_b.append(skill)

        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=1200).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens,
                             do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
        inp_len = enc["input_ids"].shape[1]

        for j in range(len(indices)):
            decoded = tokenizer.decode(out[j][inp_len:], skip_special_tokens=True)
            pred = parse_cot_answer(decoded)
            all_preds[skills_b[j]].append(pred)
            all_trues[skills_b[j]].append(trues_b[j])

    return all_preds, all_trues


@torch.no_grad()
def collect_llm_probs(model, tokenizer, dataset, device, label_ids, batch_size=8):
    """
    Standard prompt inference: extract per-class probabilities via first-token scoring.
    Uses model.generate with max_new_tokens=1, output_scores=True.
    Returns {skill: (N, 3) probs} and {skill: [int true]}.
    """
    # Collect per-skill, per-session — need to reorder by session_idx
    n_sessions = len(dataset.df)
    skill_probs = {s: np.zeros((n_sessions, 3), dtype=np.float32) for s in SKILLS}
    skill_trues = {s: [None] * n_sessions for s in SKILLS}

    for i in range(0, len(dataset), batch_size):
        indices = list(range(i, min(i + batch_size, len(dataset))))
        prompts, sess_idxs, skills_b, trues_b = [], [], [], []

        for idx in indices:
            sess_idx, skill = dataset.index[idx]
            row       = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names,
                                 dataset.features[sess_idx].tolist()))
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_prompt(feat_dict, skill)},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ))
            sess_idxs.append(sess_idx)
            skills_b.append(skill)
            trues_b.append(int(row[f"{skill}_label"]))

        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=900).to(device)
        out = model.generate(
            **enc, max_new_tokens=1, do_sample=False,
            return_dict_in_generate=True, output_scores=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        vocab_logits = out.scores[0]   # (B, vocab_size)
        for j in range(len(indices)):
            raw = torch.stack([
                vocab_logits[j, label_ids["low"]].max(),
                vocab_logits[j, label_ids["medium"]].max(),
                vocab_logits[j, label_ids["high"]].max(),
            ])  # (3,)
            p = F.softmax(raw, dim=0).cpu().numpy()
            skill_probs[skills_b[j]][sess_idxs[j]] = p
            skill_trues[skills_b[j]][sess_idxs[j]] = trues_b[j]

    # Convert to list
    skill_trues_out = {s: [int(v) for v in skill_trues[s]] for s in SKILLS}
    return skill_probs, skill_trues_out


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--option",      type=int, default=0,
                   help="0=all options (default), 1/2/3 = specific option")
    p.add_argument("--batch_size",  type=int, default=4,
                   help="LLM CoT batch size (default 4)")
    p.add_argument("--max_new_tokens", type=int, default=150)
    return p.parse_args()


def main():
    args = parse_args()
    run_all  = args.option == 0
    run_opt1 = run_all or args.option == 1
    run_opt2 = run_all or args.option == 2
    run_opt3 = run_all or args.option == 3

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load 100Hz encoder (baseline: win_dim=128) ───────────────────────────
    print("Loading 100Hz hierarchical encoder (baseline win_dim=128)...")
    imu_model = HierarchicalIMU(win_dim=128, dropout=0.3).to(device)
    imu_model.load_state_dict(torch.load(IMU_CKPT, map_location=device))
    imu_model.eval()

    x_100, pre_100, df_100 = load_100hz_data(NPZ_100HZ, CSV_PATH)

    # ── Load LLM (skill-specific LoRA) ───────────────────────────────────────
    print(f"\nLoading tokenizer from {SS_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(SS_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base LLM (FP16) ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    )
    print("Loading skill-specific LoRA adapter ...")
    llm = PeftModel.from_pretrained(base, SS_MODEL)
    llm.eval()
    llm_device = next(llm.parameters()).device

    label_ids = get_label_token_ids(tokenizer)
    print(f"Label token IDs: { {k: v for k, v in label_ids.items()} }")

    features, feat_names, df_feat = load_data(NPZ_FEAT, CSV_PATH)

    all_results = {}

    for split in ["val", "test"]:
        print(f"\n{'#'*60}")
        print(f"  SPLIT: {split.upper()}")
        print(f"{'#'*60}")

        # ── 100Hz inference ───────────────────────────────────────────────
        imu_ds = IMU100HzDataset(x_100, pre_100, df_100, split)
        imu_loader = DataLoader(imu_ds, batch_size=32, shuffle=False, num_workers=2)

        print(f"\n[100Hz] Collecting probs + attention weights ({split})...")
        imu_probs, imu_trues, attn_weights = collect_imu_attn(imu_model, imu_loader, device)
        # attn_weights: (N_split, N_WIN=96)

        # ── Build per-session attention summaries for Option 3 ────────────
        attn_summaries = [attn_to_text(attn_weights[i]) for i in range(len(attn_weights))]

        # ── LLM CoT predictions (Options 1 & 3) ──────────────────────────
        llm_ds = MindfulnessLLMDataset(
            features, feat_names, df_feat, tokenizer,
            split=split, max_length=1024
        )

        split_results = {}

        # ═══════════════ OPTION 1: Skill-select ═══════════════════════════
        if run_opt1:
            print(f"\n{'='*58}")
            print(f"  OPTION 1 | {split.upper()} | Skill-select: LLM CoT (conc+clarity) + 100Hz (equan)")
            print(f"{'='*58}")

            llm_cot_preds, llm_cot_trues = collect_llm_cot_preds(
                llm, tokenizer, llm_ds, llm_device,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
            )

            hybrid1_preds = {
                "concentration": llm_cot_preds["concentration"],
                "clarity":       llm_cot_preds["clarity"],
                "equanimity":    imu_probs["equanimity"].argmax(axis=1).tolist(),
            }
            hybrid1_trues = {
                "concentration": llm_cot_trues["concentration"],
                "clarity":       llm_cot_trues["clarity"],
                "equanimity":    imu_trues["equanimity"],
            }
            m1 = compute_metrics(hybrid1_preds, hybrid1_trues)
            print_metrics(m1, tag="Option 1: LLM CoT (conc+clarity) + 100Hz (equanimity)")
            split_results["option1_skill_select"] = m1

            # Reference: pure LLM CoT
            m_llm = compute_metrics(llm_cot_preds, llm_cot_trues)
            print_metrics(m_llm, tag="Reference: Pure LLM CoT")
            split_results["reference_llm_cot"] = m_llm

            with open(f"{OUTPUT_DIR}/{split}_option1.json", "w") as f:
                json.dump({"hybrid": m1, "llm_cot_reference": m_llm}, f, indent=2)

        # ═══════════════ OPTION 2: Logit-level avg ════════════════════════
        if run_opt2:
            print(f"\n{'='*58}")
            print(f"  OPTION 2 | {split.upper()} | Logit avg: LLM first-token + 100Hz")
            print(f"{'='*58}")

            print("  Collecting LLM first-token probabilities (standard prompt)...")
            llm_probs, llm_trues = collect_llm_probs(
                llm, tokenizer, llm_ds, llm_device, label_ids,
                batch_size=args.batch_size * 2
            )

            # Average probs per skill; 100Hz and LLM share the same session order
            avg_probs = {s: (llm_probs[s] + imu_probs[s]) / 2 for s in SKILLS}
            avg_preds = {s: avg_probs[s].argmax(axis=1).tolist() for s in SKILLS}

            m2 = compute_metrics(avg_preds, llm_trues)
            print_metrics(m2, tag="Option 2: (LLM first-token + 100Hz) / 2")

            # Baselines for comparison
            imu_preds = {s: imu_probs[s].argmax(axis=1).tolist() for s in SKILLS}
            m_imu = compute_metrics(imu_preds, imu_trues)
            llm_hard_preds = {s: llm_probs[s].argmax(axis=1).tolist() for s in SKILLS}
            m_llm_std = compute_metrics(llm_hard_preds, llm_trues)

            print_metrics(m_imu,     tag="Reference: 100Hz only")
            print_metrics(m_llm_std, tag="Reference: LLM standard prompt")

            # Skill-select from logit avg (best source per skill)
            ss2_preds = {
                "concentration": avg_probs["concentration"].argmax(axis=1).tolist(),
                "clarity":       avg_probs["clarity"].argmax(axis=1).tolist(),
                "equanimity":    imu_probs["equanimity"].argmax(axis=1).tolist(),
            }
            m2_ss = compute_metrics(ss2_preds, llm_trues)
            print_metrics(m2_ss, tag="Option 2b: logit-avg conc+clarity + 100Hz equan")

            split_results["option2_logit_avg"]      = m2
            split_results["option2b_logit_avg_ss"]  = m2_ss
            split_results["ref_imu_only"]           = m_imu
            split_results["ref_llm_std"]            = m_llm_std

            with open(f"{OUTPUT_DIR}/{split}_option2.json", "w") as f:
                json.dump({
                    "logit_avg":        m2,
                    "logit_avg_ss":     m2_ss,
                    "imu_reference":    m_imu,
                    "llm_std_reference": m_llm_std,
                }, f, indent=2)

        # ═══════════════ OPTION 3: Attention injection ════════════════════
        if run_opt3:
            print(f"\n{'='*58}")
            print(f"  OPTION 3 | {split.upper()} | 100Hz attn summary → LLM CoT prompt")
            print(f"{'='*58}")

            print("  Sample attention summary (session 0):")
            print("  " + attn_summaries[0].replace("\n", "\n  "))

            llm_attn_preds, llm_attn_trues = collect_llm_cot_preds(
                llm, tokenizer, llm_ds, llm_device,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                attn_summaries=attn_summaries
            )
            m3 = compute_metrics(llm_attn_preds, llm_attn_trues)
            print_metrics(m3, tag="Option 3: LLM CoT + 100Hz attn summary injected")

            # Comparison vs plain CoT (use cached if already computed in option 1)
            if "reference_llm_cot" in split_results:
                m_ref = split_results["reference_llm_cot"]
                d_ov   = m3["overall_macro_f1"]          - m_ref["overall_macro_f1"]
                d_conc = m3["concentration"]["macro_f1"] - m_ref["concentration"]["macro_f1"]
                d_clar = m3["clarity"]["macro_f1"]       - m_ref["clarity"]["macro_f1"]
                d_equa = m3["equanimity"]["macro_f1"]    - m_ref["equanimity"]["macro_f1"]
                print(f"\n  Delta vs plain CoT:  overall={d_ov:+.4f}  "
                      f"conc={d_conc:+.4f}  clarity={d_clar:+.4f}  equan={d_equa:+.4f}")

            split_results["option3_attn_inject"] = m3

            with open(f"{OUTPUT_DIR}/{split}_option3.json", "w") as f:
                json.dump({"attn_inject": m3}, f, indent=2)

        all_results[split] = split_results

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'#'*60}")
    print("  FINAL SUMMARY — TEST")
    print(f"{'#'*60}")
    prev = {
        "Prev best (CoT+LoRA)":       0.6561,
        "Prev 100Hz skill_select":    0.6232,
    }
    for name, f1 in prev.items():
        print(f"  {name:<36s}  Overall F1 = {f1:.4f}")
    print()
    test = all_results.get("test", {})
    for key, m in test.items():
        if isinstance(m, dict) and "overall_macro_f1" in m:
            print(f"  {key:<36s}  Overall F1 = {m['overall_macro_f1']:.4f}")

    with open(f"{OUTPUT_DIR}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
