"""
LoRA fine-tuning (continued) with 100Hz window-attention summary injected into prompts.

Strategy:
  - Start from artifacts/llm_lora_skill_specific/best_model  (F1=0.6475)
  - Precompute per-session window attention weights from the 100Hz baseline encoder
  - Inject a [TEMPORAL PATTERN] section (early/mid/late thirds, peak window, spread)
    between the sensor features and the [TASK] block in every prompt
  - Continue fine-tuning the LoRA adapter with the new prompt format for 5 epochs
  - Evaluate with both standard+attn and CoT+attn prompts

This tests whether the LLM can learn to exploit raw temporal structure it cannot
derive from the 74 aggregate statistics alone.

Usage:
    python run_llm_lora_attn.py               # full train + eval
    python run_llm_lora_attn.py --eval_only   # evaluate saved checkpoint
    python run_llm_lora_attn.py --epochs 3 --lr 5e-5
"""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from collections import Counter
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from imu_encoder.model_100hz    import HierarchicalIMU
from imu_encoder.dataset_100hz  import IMU100HzDataset, load_100hz_data
from imu_encoder.dataset        import SKILLS
from llm_mindfulness.dataset    import (
    MindfulnessLLMDataset, collate_fn, load_data,
    SYSTEM_MSG, LABEL_COL, LABEL_NAME_COL,
)
from llm_mindfulness.feature_to_text import (
    LABEL_NAMES, features_to_text, SKILL_DESCRIPTIONS,
    build_answer, parse_answer_single, parse_cot_answer,
)
from llm_mindfulness.evaluate import compute_metrics, print_metrics

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FEAT   = "artifacts/sensor_cache_steps512.npz"
NPZ_100HZ  = "artifacts/imu_session_100hz.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
START_CKPT = "artifacts/llm_lora_skill_specific/best_model"
IMU_CKPT   = "artifacts/imu_encoder_100hz/best_model.pt"
OUTPUT_DIR = "artifacts/llm_lora_attn"
ATTN_CACHE = "artifacts/hybrid_fusion"   # store precomputed attention weights here

N_WIN = 96    # windows per session in the 100Hz encoder

LABEL_TOKEN_IDS = None   # set after tokenizer loads


# ── Attention summary ───────────────────────────────────────────────────────

def attn_to_text(weights: np.ndarray) -> str:
    n3 = N_WIN // 3
    early = float(weights[:n3].sum())
    mid   = float(weights[n3:2*n3].sum())
    late  = float(weights[2*n3:].sum())
    peak_win = int(weights.argmax())
    peak_sec = peak_win * 5          # 5 s per window
    attn_std = float(weights.std())
    eps = 1e-10
    entropy = float(-np.sum(weights * np.log(weights + eps)))
    norm_ent = entropy / np.log(N_WIN)
    if norm_ent > 0.85:
        spread_desc = "diffuse (attention spread evenly)"
    elif norm_ent > 0.65:
        spread_desc = "moderate (partially concentrated)"
    else:
        spread_desc = "focused (concentrated in specific moments)"
    return (
        "[TEMPORAL PATTERN — 5-second window importance from deep encoder]\n"
        f"Session thirds: early={early:.3f} | mid={mid:.3f} | late={late:.3f}\n"
        f"Peak window: {peak_win}/{N_WIN} (~{peak_sec}s) | Spread: {attn_std:.4f} std\n"
        f"Attention distribution: {spread_desc}"
    )


# ── Prompt builders with attention ──────────────────────────────────────────

def build_prompt_with_attn(feat_dict: dict, skill: str, attn_text: str) -> str:
    sensor_text = features_to_text(feat_dict)
    desc = SKILL_DESCRIPTIONS[skill]
    return (
        f"{sensor_text}\n\n"
        f"{attn_text}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data and temporal attention pattern above from a "
        f"mindfulness meditation session, predict the participant's post-session "
        f"**{skill}** score ({desc}).\n"
        f"Answer with exactly one word — low, medium, or high:"
    )


def build_cot_prompt_with_attn(feat_dict: dict, skill: str, attn_text: str) -> str:
    sensor_text = features_to_text(feat_dict)
    desc = SKILL_DESCRIPTIONS[skill]
    return (
        f"{sensor_text}\n\n"
        f"{attn_text}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data and temporal attention pattern above from a "
        f"mindfulness meditation session, predict the participant's post-session "
        f"**{skill}** score ({desc}).\n\n"
        f"Think step by step:\n"
        f"1. What do the accelerometer patterns reveal about body movement and stillness?\n"
        f"2. What do the gyroscope patterns reveal about postural stability and micro-movements?\n"
        f"3. What does the temporal attention pattern reveal — which phase of the session "
        f"   (early/mid/late) carried the most information, and is that consistent with the skill?\n"
        f"4. Combining all signals, what do they indicate about the participant's {skill}?\n"
        f"5. Final answer (exactly one word):\n"
        f"Answer: low, medium, or high:"
    )


# ── Dataset with attention injection ────────────────────────────────────────

class AttnMindfulnessDataset(MindfulnessLLMDataset):
    """
    Extends MindfulnessLLMDataset to prepend a [TEMPORAL PATTERN] block
    (derived from the 100Hz encoder's window attention weights) into every prompt.

    attn_texts : list of str, length = number of sessions in this split.
                 attn_texts[i] is the attention summary for split-local session i.
    """
    def __init__(self, features, feature_names, df, tokenizer,
                 split: str, attn_texts: list,
                 max_length: int = 900, soft_alpha: float = 0.2):
        super().__init__(features, feature_names, df, tokenizer,
                         split=split, max_length=max_length, soft_alpha=soft_alpha)
        assert len(attn_texts) == len(self.df), (
            f"attn_texts length {len(attn_texts)} != sessions in split {len(self.df)}"
        )
        self.attn_texts = attn_texts

    def __getitem__(self, idx):
        sess_idx, skill = self.index[idx]
        row      = self.df.iloc[sess_idx]
        feat_dict = dict(zip(self.feature_names, self.features[sess_idx].tolist()))
        attn_text = self.attn_texts[sess_idx]

        prompt = build_prompt_with_attn(feat_dict, skill, attn_text)
        answer = build_answer(row[LABEL_NAME_COL[skill]])

        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        tokenized = self.tokenizer(
            full_text, truncation=True, max_length=self.max_length,
            padding=False, return_tensors=None,
        )
        input_ids      = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]

        prompt_text = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        prompt_len = len(self.tokenizer(
            prompt_text, truncation=True, max_length=self.max_length,
            padding=False, return_tensors=None,
        )["input_ids"])

        labels = [-100] * prompt_len + input_ids[prompt_len:]
        labels = labels[: self.max_length]

        true_lbl = int(row[LABEL_COL[skill]])
        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,         dtype=torch.long),
            "skill":          skill,
            "true_label":     true_lbl,
            "soft_label":     torch.tensor(self._soft_matrix[true_lbl], dtype=torch.float),
        }


# ── 100Hz attention extraction ───────────────────────────────────────────────

@torch.no_grad()
def extract_attn_weights(imu_model, loader, device):
    all_attn = []

    def hook_fn(module, inp, _out):
        windows = inp[0]
        scores  = module.score(windows)
        weights = torch.softmax(scores, dim=1).squeeze(-1)
        all_attn.append(weights.detach().cpu().numpy())

    handle = imu_model.aggregator.register_forward_hook(hook_fn)
    try:
        for batch in loader:
            imu_model(batch["x_raw"].to(device), batch["pre"].to(device),
                      batch["mask"].to(device))
    finally:
        handle.remove()

    return np.concatenate(all_attn)   # (N_split, N_WIN)


def precompute_all_attn(device):
    """
    Load 100Hz baseline model, extract attention weights for all splits,
    cache to disk, and return {split: list[str]} of attention summaries.
    """
    Path(ATTN_CACHE).mkdir(parents=True, exist_ok=True)
    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)

    # Check cache first
    cache_files = {s: f"{ATTN_CACHE}/{s}_attn_weights.npy" for s in ["train", "val", "test"]}
    if all(Path(p).exists() for p in cache_files.values()):
        print("Loading cached attention weights ...")
        attn_summaries = {}
        for split in ["train", "val", "test"]:
            w = np.load(cache_files[split])
            attn_summaries[split] = [attn_to_text(w[i]) for i in range(len(w))]
        return attn_summaries

    print("Loading 100Hz encoder for attention extraction ...")
    imu_model = HierarchicalIMU(win_dim=128, dropout=0.3).to(device)
    imu_model.load_state_dict(torch.load(IMU_CKPT, map_location=device))
    imu_model.eval()

    attn_summaries = {}
    for split in ["train", "val", "test"]:
        ds     = IMU100HzDataset(x, pre, df, split)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
        print(f"  Extracting attention weights for {split} ({len(ds)} sessions)...")
        weights = extract_attn_weights(imu_model, loader, device)
        np.save(cache_files[split], weights)
        attn_summaries[split] = [attn_to_text(weights[i]) for i in range(len(weights))]
        print(f"    done. shape={weights.shape}  saved to {cache_files[split]}")

    del imu_model
    torch.cuda.empty_cache()
    return attn_summaries


# ── LLM evaluation helpers ───────────────────────────────────────────────────

@torch.no_grad()
def generate_attn_predictions(model, tokenizer, dataset: AttnMindfulnessDataset,
                               device, batch_size=8, max_new_tokens=8):
    model.eval()
    all_preds = {s: [] for s in SKILLS}
    all_trues = {s: [] for s in SKILLS}

    for i in range(0, len(dataset), batch_size):
        indices = list(range(i, min(i + batch_size, len(dataset))))
        prompts, trues_b, skills_b = [], [], []

        for idx in indices:
            sess_idx, skill = dataset.index[idx]
            row       = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names, dataset.features[sess_idx].tolist()))
            attn_text = dataset.attn_texts[sess_idx]

            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_prompt_with_attn(feat_dict, skill, attn_text)},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ))
            trues_b.append(int(row[f"{skill}_label"]))
            skills_b.append(skill)

        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=1000).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
        inp_len = enc["input_ids"].shape[1]
        for j in range(len(indices)):
            decoded = tokenizer.decode(out[j][inp_len:], skip_special_tokens=True)
            pred = parse_answer_single(decoded)
            all_preds[skills_b[j]].append(pred)
            all_trues[skills_b[j]].append(trues_b[j])

    return all_preds, all_trues


@torch.no_grad()
def generate_attn_cot_predictions(model, tokenizer, dataset: AttnMindfulnessDataset,
                                   device, batch_size=4, max_new_tokens=200):
    model.eval()
    all_preds = {s: [] for s in SKILLS}
    all_trues = {s: [] for s in SKILLS}

    for i in range(0, len(dataset), batch_size):
        indices = list(range(i, min(i + batch_size, len(dataset))))
        prompts, trues_b, skills_b = [], [], []

        for idx in indices:
            sess_idx, skill = dataset.index[idx]
            row       = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names, dataset.features[sess_idx].tolist()))
            attn_text = dataset.attn_texts[sess_idx]

            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_cot_prompt_with_attn(feat_dict, skill, attn_text)},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ))
            trues_b.append(int(row[f"{skill}_label"]))
            skills_b.append(skill)

        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=1200).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
        inp_len = enc["input_ids"].shape[1]
        for j in range(len(indices)):
            decoded = tokenizer.decode(out[j][inp_len:], skip_special_tokens=True)
            pred = parse_cot_answer(decoded)
            all_preds[skills_b[j]].append(pred)
            all_trues[skills_b[j]].append(trues_b[j])

    return all_preds, all_trues


# ── Training ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_only",       action="store_true")
    p.add_argument("--epochs",          type=int,   default=5)
    p.add_argument("--lr",              type=float, default=5e-5)
    p.add_argument("--batch_size",      type=int,   default=4)
    p.add_argument("--grad_accum",      type=int,   default=4)
    p.add_argument("--max_length",      type=int,   default=900)
    p.add_argument("--warmup_ratio",    type=float, default=0.06)
    p.add_argument("--ordinal_lambda",  type=float, default=0.5)
    p.add_argument("--seed",            type=int,   default=42)
    return p.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args, attn_summaries):
    global LABEL_TOKEN_IDS
    set_seed(args.seed)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    features, feat_names, df = load_data(NPZ_FEAT, CSV_PATH)

    print(f"\nLoading tokenizer from {START_CKPT} ...")
    tokenizer = AutoTokenizer.from_pretrained(START_CKPT, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    LABEL_TOKEN_IDS = [tokenizer.encode(lbl, add_special_tokens=False)[0]
                       for lbl in LABEL_NAMES]
    print(f"Label token IDs: {LABEL_TOKEN_IDS}")

    print(f"Loading base LLM (FP16) ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    print(f"Loading skill-specific LoRA adapter from {START_CKPT} ...")
    model = PeftModel.from_pretrained(base, START_CKPT, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    device = next(model.parameters()).device

    train_ds = AttnMindfulnessDataset(
        features, feat_names, df, tokenizer,
        split="train", attn_texts=attn_summaries["train"],
        max_length=args.max_length,
    )
    val_ds = AttnMindfulnessDataset(
        features, feat_names, df, tokenizer,
        split="val", attn_texts=attn_summaries["val"],
        max_length=args.max_length,
    )

    pad_id = tokenizer.pad_token_id

    # Skill-specific balanced sampler (concentration labels, matching Option A)
    conc_labels = train_ds.concentration_labels
    counts = Counter(conc_labels)
    sample_weights = [1.0 / counts[lbl] for lbl in conc_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights),
                                    replacement=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        collate_fn=partial(collate_fn, pad_token_id=pad_id),
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        collate_fn=partial(collate_fn, pad_token_id=pad_id),
        num_workers=2, pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01,
    )
    total_steps  = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"\nContinuing fine-tuning for {args.epochs} epochs")
    print(f"  Train: {len(train_ds)} examples ({len(train_ds)//3} sessions)")
    print(f"  Val:   {len(val_ds)} examples")
    print(f"  LR={args.lr}  batch={args.batch_size}  grad_accum={args.grad_accum}")
    print(f"  Sampler: skill-specific balanced (concentration labels: {dict(sorted(counts.items()))})\n")

    best_f1, history = 0.0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs   = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            step_loss = outputs.loss

            # Ordinal auxiliary loss for concentration only (Option A)
            logits        = outputs.logits
            answer_pos    = (labels != -100).long().argmax(dim=1)
            batch_idx     = torch.arange(logits.size(0), device=device)
            answer_logits = logits[batch_idx, answer_pos]
            lbl_logits    = answer_logits[:, LABEL_TOKEN_IDS]
            log_probs     = F.log_softmax(lbl_logits.float(), dim=-1)
            soft_labels   = batch["soft_label"].to(device)

            conc_mask = torch.tensor(
                [s == "concentration" for s in batch["skill"]], device=device
            )
            if conc_mask.any():
                ordinal_loss = -(soft_labels[conc_mask] * log_probs[conc_mask]).sum(dim=-1).mean()
                step_loss    = step_loss + args.ordinal_lambda * ordinal_loss

            loss = step_loss / args.grad_accum
            loss.backward()
            total_loss += step_loss.item()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()), 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = total_loss / len(train_loader)

        # Validation with standard+attn prompt
        preds, trues = generate_attn_predictions(
            model, tokenizer, val_ds, device, batch_size=args.batch_size * 2
        )
        metrics = compute_metrics(preds, trues)
        val_f1 = metrics["overall_macro_f1"]

        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_F1={val_f1:.4f}  "
              f"(conc={metrics['concentration']['macro_f1']:.4f}  "
              f"clar={metrics['clarity']['macro_f1']:.4f}  "
              f"equan={metrics['equanimity']['macro_f1']:.4f})")
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_macro_f1": val_f1,
                        "per_skill": {s: metrics[s]["macro_f1"] for s in SKILLS}})

        if val_f1 > best_f1:
            best_f1 = val_f1
            model.save_pretrained(f"{OUTPUT_DIR}/best_model")
            tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
            print(f"  --> Saved best model (val F1={best_f1:.4f})")

    with open(f"{OUTPUT_DIR}/history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining done. Best val F1: {best_f1:.4f}")
    return model, tokenizer


def evaluate(tokenizer=None, attn_summaries=None):
    features, feat_names, df = load_data(NPZ_FEAT, CSV_PATH)

    if tokenizer is None:
        print("Loading tokenizer ...")
        tokenizer = AutoTokenizer.from_pretrained(f"{OUTPUT_DIR}/best_model", use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    if attn_summaries is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        attn_summaries = precompute_all_attn(device)

    print("\nLoading base model for evaluation ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, f"{OUTPUT_DIR}/best_model")
    model.eval()
    device = next(model.parameters()).device

    all_results = {}
    for split in ["val", "test"]:
        ds = AttnMindfulnessDataset(
            features, feat_names, df, tokenizer,
            split=split, attn_texts=attn_summaries[split],
            max_length=900,
        )
        all_results[split] = {}

        # Standard prompt + attention
        print(f"\n{'='*58}")
        print(f"  {split.upper()} — Standard prompt + attention injection")
        print(f"{'='*58}")
        preds, trues = generate_attn_predictions(model, tokenizer, ds, device, batch_size=8)
        m_std = compute_metrics(preds, trues)
        print_metrics(m_std)
        all_results[split]["std_attn"] = m_std
        with open(f"{OUTPUT_DIR}/{split}_std_metrics.json", "w") as f:
            json.dump(m_std, f, indent=2)

        # CoT + attention
        print(f"\n{'='*58}")
        print(f"  {split.upper()} — CoT + attention injection")
        print(f"{'='*58}")
        preds, trues = generate_attn_cot_predictions(model, tokenizer, ds, device, batch_size=4)
        m_cot = compute_metrics(preds, trues)
        print_metrics(m_cot)
        all_results[split]["cot_attn"] = m_cot
        with open(f"{OUTPUT_DIR}/{split}_cot_metrics.json", "w") as f:
            json.dump(m_cot, f, indent=2)

    # Compare against previous bests
    prev = {
        "Prev best (CoT + skill-specific LoRA)":       0.6561,
        "Option 1 hybrid skill_select (no retrain)":   0.6622,
    }
    print(f"\n{'#'*60}")
    print("  COMPARISON — TEST")
    print(f"{'#'*60}")
    for name, f1 in prev.items():
        print(f"  {name:<48s}  F1={f1:.4f}")
    print()
    for key, m in all_results.get("test", {}).items():
        print(f"  {'Retrained LoRA+attn: '+key:<48s}  F1={m['overall_macro_f1']:.4f}")

    with open(f"{OUTPUT_DIR}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR}/")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Always precompute attention weights first (before loading LLM to save GPU memory)
    attn_summaries = precompute_all_attn(device)

    if args.eval_only:
        evaluate(attn_summaries=attn_summaries)
    else:
        model, tokenizer = train(args, attn_summaries)
        print("\nEvaluating best checkpoint ...")
        evaluate(tokenizer=tokenizer, attn_summaries=attn_summaries)


if __name__ == "__main__":
    main()
