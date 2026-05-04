"""
LoRA fine-tuning of Llama-3.1-8B-Instruct on mindfulness IMU features.

Usage:
    python run_llm_lora.py                       # train + eval
    python run_llm_lora.py --eval_only           # load best checkpoint and evaluate
    python run_llm_lora.py --epochs 5 --lr 1e-4  # custom hyperparams
"""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Suppress TF noise if tensorflow is installed
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from peft import LoraConfig, TaskType, get_peft_model, PeftModel

from llm_mindfulness.dataset import MindfulnessLLMDataset, collate_fn, load_data
from llm_mindfulness.evaluate import (
    compute_metrics, generate_predictions, generate_cascaded_predictions, print_metrics
)

# ── paths ────────────────────────────────────────────────────────────────────
NPZ_PATH = "artifacts/sensor_cache_steps512.npz"
CSV_PATH = "artifacts/user_session_split.csv"
MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
OUTPUT_DIR = "artifacts/llm_lora"
OUTPUT_DIR_CASCADED = "artifacts/llm_lora_cascaded"
OUTPUT_DIR_BO = "artifacts/llm_lora_balanced_ordinal"

# label token IDs for [low, medium, high] in Llama tokenizer
LABEL_TOKEN_IDS = None  # initialised after tokenizer loads

# ── default hyperparameters ───────────────────────────────────────────────────
DEFAULTS = dict(
    epochs=10,
    lr=2e-4,
    batch_size=4,
    grad_accum=4,
    max_length=768,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    warmup_ratio=0.06,
    seed=42,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--cascaded", action="store_true",
                   help="Train with cascaded prompts for concentration (uses true clarity+equanimity labels)")
    p.add_argument("--balanced", action="store_true",
                   help="Class-balanced sampling: upsample under-represented labels")
    p.add_argument("--ordinal", action="store_true",
                   help="Add ordinal soft-label auxiliary loss at the answer token position")
    p.add_argument("--ordinal_lambda", type=float, default=0.5,
                   help="Weight of ordinal auxiliary loss (default 0.5)")
    for k, v in DEFAULTS.items():
        t = type(v)
        p.add_argument(f"--{k}", type=t, default=v)
    return p.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model_and_tokenizer(args):
    global LABEL_TOKEN_IDS
    print(f"Loading tokenizer from {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # for generation
    from llm_mindfulness.feature_to_text import LABEL_NAMES
    LABEL_TOKEN_IDS = [tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in LABEL_NAMES]
    print(f"Label token IDs: {LABEL_TOKEN_IDS}")

    print(f"Loading model (FP16) ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",          # spreads across available GPUs
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    # Required for gradient checkpointing to work with frozen base weights
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()
    return model, tokenizer


def _out_dir(args) -> str:
    if args.cascaded:
        return OUTPUT_DIR_CASCADED
    if args.balanced or args.ordinal:
        return OUTPUT_DIR_BO
    return OUTPUT_DIR


def train(args):
    set_seed(args.seed)
    out_dir = _out_dir(args)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)
    model, tokenizer = build_model_and_tokenizer(args)

    train_ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                     split="train", max_length=args.max_length,
                                     cascaded=args.cascaded)
    val_ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                   split="val", max_length=args.max_length,
                                   cascaded=args.cascaded)

    pad_id = tokenizer.pad_token_id

    if args.balanced:
        flat_labels = train_ds.flat_labels
        counts = Counter(flat_labels)
        sample_weights = [1.0 / counts[lbl] for lbl in flat_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            collate_fn=partial(collate_fn, pad_token_id=pad_id),
            num_workers=2, pin_memory=True,
        )
        print(f"Balanced sampler: class counts {dict(sorted(counts.items()))}")
    else:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            collate_fn=partial(collate_fn, pad_token_id=pad_id),
            num_workers=2, pin_memory=True,
        )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=partial(collate_fn, pad_token_id=pad_id),
        num_workers=2, pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01,
    )
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Determine primary device (first GPU)
    device = next(model.parameters()).device

    best_f1 = 0.0
    history = []

    flags = []
    if args.balanced: flags.append("balanced")
    if args.ordinal:  flags.append(f"ordinal(λ={args.ordinal_lambda})")
    if args.cascaded: flags.append("cascaded")
    print(f"\nTraining for {args.epochs} epochs | {len(train_ds)} train ({len(train_ds)//3} sessions×3 skills) | {len(val_ds)} val")
    print(f"Batch={args.batch_size} | GradAccum={args.grad_accum} | LR={args.lr} | flags=[{', '.join(flags) or 'none'}]\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            # Always use the model's built-in loss (required for gradient checkpointing)
            outputs   = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            step_loss = outputs.loss

            if args.ordinal:
                # Ordinal auxiliary loss at the answer token using already-computed logits
                logits       = outputs.logits                                      # (B, seq_len, vocab)
                answer_pos   = (labels != -100).long().argmax(dim=1)              # (B,)
                batch_idx    = torch.arange(logits.size(0), device=device)
                answer_logits = logits[batch_idx, answer_pos]                      # (B, vocab)
                lbl_logits   = answer_logits[:, LABEL_TOKEN_IDS]                   # (B, 3)
                log_probs    = F.log_softmax(lbl_logits.float(), dim=-1)           # (B, 3)
                soft_labels  = batch["soft_label"].to(device)                      # (B, 3)
                ordinal_loss = -(soft_labels * log_probs).sum(dim=-1).mean()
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

        # Validation — use cascaded evaluation when training in cascaded mode
        if args.cascaded:
            preds, trues = generate_cascaded_predictions(model, tokenizer, val_ds, device, batch_size=8)
        else:
            preds, trues = generate_predictions(model, tokenizer, val_ds, device, batch_size=8)
        metrics = compute_metrics(preds, trues)
        val_f1 = metrics["overall_macro_f1"]

        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_macro_F1={val_f1:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_macro_f1": val_f1})

        if val_f1 > best_f1:
            best_f1 = val_f1
            model.save_pretrained(f"{out_dir}/best_model")
            tokenizer.save_pretrained(f"{out_dir}/best_model")
            print(f"  --> Saved best model (F1={best_f1:.4f})")

    with open(f"{out_dir}/history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining done. Best val macro F1: {best_f1:.4f}")
    return model, tokenizer


def evaluate_checkpoint(args=None, tokenizer=None):
    cascaded = getattr(args, "cascaded", False)
    out_dir  = _out_dir(args) if args is not None else OUTPUT_DIR
    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    if tokenizer is None:
        print("Loading tokenizer ...")
        tokenizer = AutoTokenizer.from_pretrained(f"{out_dir}/best_model", use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    print("Loading base model ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    print("Loading LoRA adapter ...")
    model = PeftModel.from_pretrained(base_model, f"{out_dir}/best_model")
    model.eval()

    device = next(model.parameters()).device

    for split_name in ["val", "test"]:
        ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                   split=split_name, max_length=768,
                                   cascaded=cascaded)
        if cascaded:
            preds, trues = generate_cascaded_predictions(model, tokenizer, ds, device, batch_size=8)
        else:
            preds, trues = generate_predictions(model, tokenizer, ds, device, batch_size=8)
        metrics = compute_metrics(preds, trues)
        print(f"\n{'─'*55}")
        print(f"  {split_name.upper()} SET RESULTS")
        print_metrics(metrics)
        with open(f"{out_dir}/{split_name}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)


if __name__ == "__main__":
    args = parse_args()

    if args.eval_only:
        evaluate_checkpoint(args=args)
    else:
        model, tokenizer = train(args)
        print("\nEvaluating best checkpoint on val and test sets ...")
        evaluate_checkpoint(args=args, tokenizer=tokenizer)
