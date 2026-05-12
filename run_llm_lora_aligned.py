"""
Multimodal LoRA fine-tuning: 100Hz encoder + LLM via alignment module.

Architecture (LLaVA-style):
  1. HierarchicalIMU (frozen) extracts 4 segment embeddings per session
     [global, early, mid, late] each of dim=128
  2. AlignmentMLP projects them to 4 soft tokens of dim=4096 (LLM hidden size)
  3. Soft tokens are prepended to the LLM text token embeddings
  4. LLM + LoRA reasons over [soft_tokens | sensor_text_tokens] jointly

Trainable: AlignmentMLP (~10M params) + LoRA (~42M params)
Frozen:    HierarchicalIMU (100Hz baseline) + LLM base weights

Start from scratch (fresh LoRA) so the model learns to use soft tokens from step 1.

Usage:
    python run_llm_lora_aligned.py                    # train + eval
    python run_llm_lora_aligned.py --eval_only        # evaluate saved checkpoint
    python run_llm_lora_aligned.py --epochs 10 --lr 1e-4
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
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from imu_encoder.model_100hz    import HierarchicalIMU
from imu_encoder.dataset_100hz  import load_100hz_data
from imu_encoder.dataset        import SKILLS
from imu_encoder.alignment      import AlignmentMLP, extract_segment_embeddings, N_SOFT_TOKENS
from llm_mindfulness.dataset    import (
    MindfulnessLLMDataset, load_data,
    SYSTEM_MSG, LABEL_COL, LABEL_NAME_COL,
)
from llm_mindfulness.feature_to_text import (
    LABEL_NAMES, build_prompt, build_cot_prompt, build_answer,
    parse_answer_single, parse_cot_answer,
)
from llm_mindfulness.evaluate import compute_metrics, print_metrics

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FEAT   = "artifacts/sensor_cache_steps512.npz"
NPZ_100HZ  = "artifacts/imu_session_100hz.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
IMU_CKPT   = "artifacts/imu_encoder_100hz/best_model.pt"   # baseline: equanimity=0.6751
OUTPUT_DIR = "artifacts/llm_lora_aligned"

LLM_DIM    = 4096    # Llama-3.1-8B hidden size
ENC_DIM    = 128     # HierarchicalIMU win_dim (baseline)

LABEL_TOKEN_IDS = None


# ── Combined dataset ────────────────────────────────────────────────────────

class AlignedMindfulnessDataset(MindfulnessLLMDataset):
    """
    Extends MindfulnessLLMDataset to also return raw 100Hz IMU tensors.
    The IMU data is used by the alignment module during training/eval.

    x_100hz : (N_split, 6, 48000) normalised raw sessions
    pre_imu : (N_split, 3) normalised pre-session scores (for IMU encoder)
    """
    def __init__(self, features, feature_names, df, tokenizer,
                 split: str, x_100hz: np.ndarray, pre_imu: np.ndarray,
                 max_length: int = 800, soft_alpha: float = 0.2):
        super().__init__(features, feature_names, df, tokenizer,
                         split=split, max_length=max_length, soft_alpha=soft_alpha)
        assert len(x_100hz) == len(self.df)
        self.x_100hz = x_100hz
        self.pre_imu = pre_imu

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        sess_idx = self.index[idx][0]
        item["x_raw"]   = torch.from_numpy(self.x_100hz[sess_idx].copy())
        item["pre_imu"] = torch.from_numpy(self.pre_imu[sess_idx].copy())
        item["win_mask"] = torch.ones(96, dtype=torch.bool)
        return item


def collate_aligned(batch, pad_token_id: int):
    max_len = max(b["input_ids"].size(0) for b in batch)
    ids, attn, lbls, soft, true, skill, x_raw, pre_imu, win_mask = \
        [], [], [], [], [], [], [], [], []

    for b in batch:
        pad = max_len - b["input_ids"].size(0)
        ids.append(torch.cat([b["input_ids"],
                               torch.full((pad,), pad_token_id, dtype=torch.long)]))
        attn.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
        lbls.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        soft.append(b["soft_label"])
        true.append(b["true_label"])
        skill.append(b["skill"])
        x_raw.append(b["x_raw"])
        pre_imu.append(b["pre_imu"])
        win_mask.append(b["win_mask"])

    return {
        "input_ids":      torch.stack(ids),
        "attention_mask": torch.stack(attn),
        "labels":         torch.stack(lbls),
        "soft_label":     torch.stack(soft),
        "true_label":     torch.tensor(true),
        "skill":          skill,
        "x_raw":          torch.stack(x_raw),
        "pre_imu":        torch.stack(pre_imu),
        "win_mask":       torch.stack(win_mask),
    }


# ── Forward helpers ──────────────────────────────────────────────────────────

def build_multimodal_inputs(model_llm, alignment_mlp, imu_model,
                             batch, imu_device, llm_device, K=N_SOFT_TOKENS):
    """
    Build inputs_embeds, attention_mask, labels with soft-token prefix.

    Returns:
      inputs_embeds  (B, K+seq_len, 4096)
      full_attn_mask (B, K+seq_len)
      full_labels    (B, K+seq_len)
    """
    B = batch["input_ids"].size(0)

    # ── Encoder (frozen, no grad) ────────────────────────────────────────────
    x_raw   = batch["x_raw"].to(imu_device)
    pre_imu = batch["pre_imu"].to(imu_device)
    win_mask = batch["win_mask"].to(imu_device)

    with torch.no_grad():
        seg_embs = extract_segment_embeddings(imu_model, x_raw, pre_imu, win_mask)
    seg_embs = seg_embs.to(llm_device)   # float32, (B, K, 128)

    # ── Alignment MLP (trainable, grad flows) runs in float32 ─────────────────
    llm_dtype   = next(model_llm.parameters()).dtype
    soft_tokens = alignment_mlp(seg_embs).to(llm_dtype)        # (B, K, 4096)

    # ── Text embeddings (frozen embedding table) ─────────────────────────────
    input_ids = batch["input_ids"].to(llm_device)
    with torch.no_grad():
        text_embeds = model_llm.get_input_embeddings()(input_ids)  # (B, seq_len, 4096)

    # ── Concatenate ───────────────────────────────────────────────────────────
    inputs_embeds = torch.cat([soft_tokens, text_embeds], dim=1)   # (B, K+seq_len, 4096)
    # Sanitize gradients here: bfloat16 FFN backward in the LLM can produce NaN when a
    # large incoming gradient meets a zero activation (inf * 0 = NaN).  Clamping at this
    # junction stops NaN from flowing into the AlignmentMLP parameters.
    if inputs_embeds.requires_grad:
        inputs_embeds.register_hook(
            lambda g: torch.nan_to_num(g, nan=0.0, posinf=1e4, neginf=-1e4)
        )

    prefix_ones  = torch.ones(B, K, dtype=torch.long, device=llm_device)
    full_attn    = torch.cat([prefix_ones, batch["attention_mask"].to(llm_device)], dim=1)

    prefix_neg   = torch.full((B, K), -100, dtype=torch.long, device=llm_device)
    full_labels  = torch.cat([prefix_neg, batch["labels"].to(llm_device)], dim=1)

    return inputs_embeds, full_attn, full_labels


# ── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_aligned_predictions(model_llm, alignment_mlp, imu_model,
                                  dataset, imu_device, llm_device,
                                  tokenizer, batch_size=8, max_new_tokens=8,
                                  cot=False, debug_n=0):
    """
    Run inference over a dataset.  Returns {skill: [int pred]}, {skill: [int true]}.
    debug_n: print raw decoded outputs for the first N samples (0 = silent).
    """
    model_llm.eval()
    alignment_mlp.eval()

    all_preds = {s: [] for s in SKILLS}
    all_trues = {s: [] for s in SKILLS}
    n_debugged = 0

    for i in range(0, len(dataset), batch_size):
        indices = list(range(i, min(i + batch_size, len(dataset))))
        prompts, trues_b, skills_b, x_raws, pre_imus, win_masks = \
            [], [], [], [], [], []

        for idx in indices:
            sess_idx, skill = dataset.index[idx]
            row       = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names,
                                 dataset.features[sess_idx].tolist()))

            fn = build_cot_prompt if cot else build_prompt
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": fn(feat_dict, skill)},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ))
            trues_b.append(int(row[f"{skill}_label"]))
            skills_b.append(skill)
            x_raws.append(torch.from_numpy(dataset.x_100hz[sess_idx].copy()))
            pre_imus.append(torch.from_numpy(dataset.pre_imu[sess_idx].copy()))
            win_masks.append(torch.ones(96, dtype=torch.bool))

        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=900).to(llm_device)

        # Soft tokens (alignment MLP runs in float32; cast output to fp16 for LLM)
        x_raw_b   = torch.stack(x_raws).to(imu_device)
        pre_imu_b = torch.stack(pre_imus).to(imu_device)
        mask_b    = torch.stack(win_masks).to(imu_device)
        seg_embs  = extract_segment_embeddings(imu_model, x_raw_b, pre_imu_b, mask_b)
        seg_embs  = seg_embs.to(llm_device)                     # float32
        llm_dtype = next(model_llm.parameters()).dtype
        soft_toks = alignment_mlp(seg_embs).to(llm_dtype)       # (B, 4, 4096)

        text_embs = model_llm.get_input_embeddings()(enc["input_ids"])
        inputs_embeds = torch.cat([soft_toks, text_embs], dim=1)

        B = len(indices)
        prefix_ones = torch.ones(B, N_SOFT_TOKENS, dtype=torch.long, device=llm_device)
        full_attn   = torch.cat([prefix_ones, enc["attention_mask"]], dim=1)

        out = model_llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        # With inputs_embeds, generate() returns ONLY the newly generated token IDs
        # (no input prefix in the output tensor), so decode from index 0.
        for j in range(B):
            decoded = tokenizer.decode(out[j], skip_special_tokens=True)
            pred = parse_cot_answer(decoded) if cot else parse_answer_single(decoded)
            all_preds[skills_b[j]].append(pred)
            all_trues[skills_b[j]].append(trues_b[j])
            if n_debugged < debug_n:
                label_names = ["low", "medium", "high"]
                print(f"  [DBG] skill={skills_b[j]} true={label_names[trues_b[j]]} "
                      f"pred={label_names[pred]} raw={repr(decoded[:80])}")
                n_debugged += 1

    return all_preds, all_trues


# ── Training ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_only",      action="store_true")
    p.add_argument("--epochs",         type=int,   default=10)
    p.add_argument("--lr",             type=float, default=1e-4)
    p.add_argument("--batch_size",     type=int,   default=2)
    p.add_argument("--grad_accum",     type=int,   default=8)
    p.add_argument("--no_grad_ckpt",   action="store_true",
                   help="disable gradient checkpointing (use only if debugging NaN)")
    p.add_argument("--max_length",     type=int,   default=800)
    p.add_argument("--warmup_ratio",   type=float, default=0.06)
    p.add_argument("--ordinal_lambda", type=float, default=0.5)
    p.add_argument("--lora_r",         type=int,   default=16)
    p.add_argument("--lora_alpha",     type=int,   default=32)
    p.add_argument("--lora_dropout",   type=float, default=0.05)
    p.add_argument("--seed",           type=int,   default=42)
    return p.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    global LABEL_TOKEN_IDS
    args = parse_args()
    set_seed(args.seed)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Reduce CUDA allocator fragmentation (recommended by PyTorch OOM error message)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    # Disable Flash Attention — its backward produces NaN with zero-init soft tokens
    # (zero Q/K → uniform attention scores → degenerate fused-kernel backward)
    torch.backends.cuda.enable_flash_sdp(False)

    # ── Load 100Hz encoder (frozen) ──────────────────────────────────────────
    print("\nLoading 100Hz encoder (frozen) ...")
    imu_model = HierarchicalIMU(win_dim=ENC_DIM, dropout=0.3).to(device)
    imu_model.load_state_dict(torch.load(IMU_CKPT, map_location=device))
    imu_model.eval()
    for p in imu_model.parameters():
        p.requires_grad_(False)

    # ── Load data ────────────────────────────────────────────────────────────
    features, feat_names, df_feat = load_data(NPZ_FEAT, CSV_PATH)
    x_100, pre_100, df_100 = load_100hz_data(NPZ_100HZ, CSV_PATH)

    # Align 100Hz data to the LLM dataset's split ordering
    def get_split_imu(split):
        mask = df_100["split"].values == split
        return x_100[mask], pre_100[mask]

    # ── Load LLM + fresh LoRA ────────────────────────────────────────────────
    print("\nLoading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    LABEL_TOKEN_IDS = [tokenizer.encode(lbl, add_special_tokens=False)[0]
                       for lbl in LABEL_NAMES]
    print(f"Label token IDs: {LABEL_TOKEN_IDS}")

    llm_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading base LLM ({llm_dtype}) ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=llm_dtype, device_map="auto"
    )

    if args.eval_only:
        print("Loading saved LoRA adapter ...")
        model_llm = PeftModel.from_pretrained(base, f"{OUTPUT_DIR}/best_model")
        model_llm.eval()
        llm_device = next(model_llm.parameters()).device

        alignment_mlp = AlignmentMLP(enc_dim=ENC_DIM, llm_dim=LLM_DIM).to(llm_device)
        alignment_mlp.load_state_dict(
            torch.load(f"{OUTPUT_DIR}/best_alignment.pt", map_location=llm_device)
        )
        alignment_mlp.eval()
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model_llm = get_peft_model(base, lora_cfg)
        model_llm.enable_input_require_grads()
        if not args.no_grad_ckpt:
            # Gradient checkpointing: trades compute for memory (~5-8× activation savings).
            # use_reentrant=False is safe here — NaN root cause was zero-init, not checkpointing.
            model_llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            print("Gradient checkpointing: ON (use_reentrant=False)")
        else:
            print("Gradient checkpointing: OFF")
        model_llm.print_trainable_parameters()

        llm_device = next(model_llm.parameters()).device

        alignment_mlp = AlignmentMLP(enc_dim=ENC_DIM, llm_dim=LLM_DIM).to(llm_device)
        n_align = sum(p.numel() for p in alignment_mlp.parameters())
        print(f"AlignmentMLP params: {n_align:,}")

    imu_device = device   # 100Hz model device

    if args.eval_only:
        _run_eval(model_llm, alignment_mlp, imu_model, tokenizer,
                  features, feat_names, df_feat, get_split_imu, imu_device, llm_device)
        return

    # ── Datasets ─────────────────────────────────────────────────────────────
    x_train, pre_train = get_split_imu("train")
    x_val,   pre_val   = get_split_imu("val")

    train_ds = AlignedMindfulnessDataset(
        features, feat_names, df_feat, tokenizer,
        split="train", x_100hz=x_train, pre_imu=pre_train, max_length=args.max_length,
    )
    val_ds = AlignedMindfulnessDataset(
        features, feat_names, df_feat, tokenizer,
        split="val", x_100hz=x_val, pre_imu=pre_val, max_length=args.max_length,
    )

    pad_id = tokenizer.pad_token_id
    cfn    = partial(collate_aligned, pad_token_id=pad_id)

    # Skill-specific balanced sampler (concentration labels — Option A strategy)
    conc_labels = train_ds.concentration_labels
    counts      = Counter(conc_labels)
    weights     = [1.0 / counts[l] for l in conc_labels]
    sampler     = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              collate_fn=cfn, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                              collate_fn=cfn, num_workers=2, pin_memory=True)

    # ── Optimizer: separate LRs — AlignmentMLP gets 5× lower LR than LoRA ────
    # AlignmentMLP starts from zero-init; it needs a gentler LR to learn stably.
    lora_params   = list(filter(lambda p: p.requires_grad, model_llm.parameters()))
    align_params  = list(alignment_mlp.parameters())
    trainable_params = lora_params + align_params
    optimizer = torch.optim.AdamW([
        {"params": lora_params,  "lr": args.lr},
        {"params": align_params, "lr": args.lr / 5},
    ], weight_decay=0.01)
    total_steps  = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"\nTraining: {args.epochs} epochs | {len(train_ds)} train | {len(val_ds)} val")
    print(f"LR={args.lr}  batch={args.batch_size}  grad_accum={args.grad_accum}")
    print(f"Sampler: skill-specific balanced {dict(sorted(counts.items()))}\n")

    best_f1, history = 0.0, []

    for epoch in range(1, args.epochs + 1):
        model_llm.train()
        alignment_mlp.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            inputs_embeds, full_attn, full_labels = build_multimodal_inputs(
                model_llm, alignment_mlp, imu_model,
                batch, imu_device, llm_device
            )

            outputs   = model_llm(inputs_embeds=inputs_embeds,
                                  attention_mask=full_attn, labels=full_labels)
            step_loss = outputs.loss

            # Ordinal auxiliary loss for concentration only (Option A)
            logits     = outputs.logits
            answer_pos = (full_labels != -100).long().argmax(dim=1)
            bidx       = torch.arange(logits.size(0), device=llm_device)
            lbl_logits = logits[bidx, answer_pos][:, LABEL_TOKEN_IDS]
            log_probs  = F.log_softmax(lbl_logits.float(), dim=-1)
            soft_lbl   = batch["soft_label"].to(llm_device, dtype=torch.float32)

            conc_mask = torch.tensor(
                [s == "concentration" for s in batch["skill"]], device=llm_device
            )
            if conc_mask.any():
                ord_loss  = -(soft_lbl[conc_mask] * log_probs[conc_mask]).sum(-1).mean()
                step_loss = step_loss + args.ordinal_lambda * ord_loss

            if torch.isnan(step_loss):
                print(f"  [WARNING] NaN loss at step {step}, skipping batch")
                optimizer.zero_grad()
                continue

            (step_loss / args.grad_accum).backward()
            total_loss += step_loss.item()

            # Sanitize NaN/inf grads produced by bfloat16 FFN backward overflow.
            # Zeroing non-finite values lets finite-gradient parameters still update.
            n_nan = 0
            for p in trainable_params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                    n_nan += 1
            if n_nan and (step + 1) % args.grad_accum == 0:
                print(f"  [INFO] step {step}: sanitized {n_nan} params with non-finite grad")

            if (step + 1) % args.grad_accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    scheduler.step()
                else:
                    print(f"  [WARNING] non-finite grad norm ({grad_norm:.4f}) at step {step}, skipping optimizer step")
                optimizer.zero_grad()

        avg_loss = total_loss / len(train_loader)

        # Validation — print 6 raw generations on epoch 1 to diagnose parsing failures
        preds, trues = generate_aligned_predictions(
            model_llm, alignment_mlp, imu_model,
            val_ds, imu_device, llm_device, tokenizer,
            batch_size=max(1, args.batch_size // 2), max_new_tokens=8,
            debug_n=(6 if epoch == 1 else 0),
        )
        metrics = compute_metrics(preds, trues)
        val_f1  = metrics["overall_macro_f1"]

        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_F1={val_f1:.4f}  "
              f"(conc={metrics['concentration']['macro_f1']:.4f}  "
              f"clar={metrics['clarity']['macro_f1']:.4f}  "
              f"equan={metrics['equanimity']['macro_f1']:.4f})")
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_macro_f1": val_f1,
                        "per_skill": {s: metrics[s]["macro_f1"] for s in SKILLS}})

        if val_f1 > best_f1:
            best_f1 = val_f1
            model_llm.save_pretrained(f"{OUTPUT_DIR}/best_model")
            tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
            torch.save(alignment_mlp.state_dict(), f"{OUTPUT_DIR}/best_alignment.pt")
            print(f"  --> Saved best (val F1={best_f1:.4f})")

    with open(f"{OUTPUT_DIR}/history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining done. Best val F1: {best_f1:.4f}")

    print("\nEvaluating best checkpoint ...")
    # Reload best
    _llm_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base2 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=_llm_dtype, device_map="auto")
    model_llm = PeftModel.from_pretrained(base2, f"{OUTPUT_DIR}/best_model")
    model_llm.eval()
    alignment_mlp.load_state_dict(torch.load(f"{OUTPUT_DIR}/best_alignment.pt", map_location=llm_device))
    alignment_mlp.eval()

    _run_eval(model_llm, alignment_mlp, imu_model, tokenizer,
              features, feat_names, df_feat, get_split_imu, imu_device, llm_device)


def _run_eval(model_llm, alignment_mlp, imu_model, tokenizer,
              features, feat_names, df_feat, get_split_imu, imu_device, llm_device):
    all_results = {}
    for split in ["val", "test"]:
        x_s, pre_s = get_split_imu(split)
        ds = AlignedMindfulnessDataset(
            features, feat_names, df_feat, tokenizer,
            split=split, x_100hz=x_s, pre_imu=pre_s, max_length=800,
        )
        all_results[split] = {}

        print(f"\n{'='*60}")
        print(f"  {split.upper()} — Standard prompt + soft tokens")
        print(f"{'='*60}")
        preds, trues = generate_aligned_predictions(
            model_llm, alignment_mlp, imu_model, ds,
            imu_device, llm_device, tokenizer, batch_size=4
        )
        m_std = compute_metrics(preds, trues)
        print_metrics(m_std)
        all_results[split]["std"] = m_std
        with open(f"{OUTPUT_DIR}/{split}_std_metrics.json", "w") as f:
            json.dump(m_std, f, indent=2)

        print(f"\n{'='*60}")
        print(f"  {split.upper()} — CoT + soft tokens")
        print(f"{'='*60}")
        preds, trues = generate_aligned_predictions(
            model_llm, alignment_mlp, imu_model, ds,
            imu_device, llm_device, tokenizer, batch_size=2, max_new_tokens=150, cot=True
        )
        m_cot = compute_metrics(preds, trues)
        print_metrics(m_cot)
        all_results[split]["cot"] = m_cot
        with open(f"{OUTPUT_DIR}/{split}_cot_metrics.json", "w") as f:
            json.dump(m_cot, f, indent=2)

    # Final comparison
    prev = {
        "CoT + skill-specific LoRA (best single model)": 0.6561,
        "Option 1 hybrid skill_select (no retrain)":     0.6622,
    }
    print(f"\n{'#'*60}")
    print("  FINAL COMPARISON — TEST")
    print(f"{'#'*60}")
    for name, f1 in prev.items():
        print(f"  {name:<50s}  F1={f1:.4f}")
    print()
    for key, m in all_results.get("test", {}).items():
        label = f"Aligned ({key})"
        print(f"  {label:<50s}  F1={m['overall_macro_f1']:.4f}")

    with open(f"{OUTPUT_DIR}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
