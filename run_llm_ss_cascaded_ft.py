"""
Fine-tune the skill-specific LoRA checkpoint with cascaded prompts for concentration.

Key differences from the original skill-specific training:
  - Starts from artifacts/llm_lora_skill_specific/best_model (not random LoRA weights)
  - Concentration examples use build_cascaded_prompt with true clarity/equanimity labels
  - Clarity/equanimity examples use standard prompts (unchanged)
  - Skill-specific loss: ordinal auxiliary loss + balanced sampler on concentration labels
  - Lower LR and fewer epochs (fine-tuning, not training from scratch)
  - Validation tracks concentration F1 via predicted cascading (Pass 1 → Pass 2)

Usage:
    python run_llm_ss_cascaded_ft.py
    python run_llm_ss_cascaded_ft.py --eval_only
"""

import argparse
import json
import os
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from llm_mindfulness.dataset import MindfulnessLLMDataset, collate_fn, load_data
from llm_mindfulness.feature_to_text import LABEL_NAMES
from llm_mindfulness.evaluate import (
    generate_cascaded_predictions, compute_metrics, print_metrics
)

NPZ_PATH   = "artifacts/sensor_cache_steps512.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
SS_MODEL   = "artifacts/llm_lora_skill_specific/best_model"
OUTPUT_DIR = "artifacts/llm_lora_ss_cascaded_ft"

LABEL_TOKEN_IDS = None  # initialised after tokenizer loads


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_only",      action="store_true")
    p.add_argument("--epochs",         type=int,   default=5)
    p.add_argument("--lr",             type=float, default=5e-5)
    p.add_argument("--batch_size",     type=int,   default=4)
    p.add_argument("--grad_accum",     type=int,   default=4)
    p.add_argument("--max_length",     type=int,   default=768)
    p.add_argument("--ordinal_lambda", type=float, default=0.5)
    p.add_argument("--warmup_ratio",   type=float, default=0.06)
    p.add_argument("--seed",           type=int,   default=42)
    return p.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model_for_training():
    global LABEL_TOKEN_IDS
    print(f"Loading tokenizer from {SS_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(SS_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    LABEL_TOKEN_IDS = [tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in LABEL_NAMES]
    print(f"Label token IDs: {LABEL_TOKEN_IDS}")

    print("Loading base model (FP16) ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    )
    print(f"Loading skill-specific LoRA adapter from {SS_MODEL} ...")
    model = PeftModel.from_pretrained(base_model, SS_MODEL, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()
    return model, tokenizer


def load_model_for_eval():
    print(f"Loading tokenizer from {OUTPUT_DIR}/best_model ...")
    tokenizer = AutoTokenizer.from_pretrained(f"{OUTPUT_DIR}/best_model", use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base model (FP16) ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    )
    print(f"Loading fine-tuned LoRA adapter from {OUTPUT_DIR}/best_model ...")
    model = PeftModel.from_pretrained(base_model, f"{OUTPUT_DIR}/best_model")
    model.eval()
    return model, tokenizer


def train(args):
    set_seed(args.seed)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)
    model, tokenizer = load_model_for_training()

    # cascaded=True: concentration examples use build_cascaded_prompt with true labels
    train_ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                     split="train", max_length=args.max_length, cascaded=True)
    val_ds   = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                     split="val",   max_length=args.max_length, cascaded=True)

    pad_id = tokenizer.pad_token_id

    # Balanced sampler on concentration labels (same as skill-specific training)
    conc_labels = train_ds.concentration_labels
    counts = Counter(conc_labels)
    sample_weights = [1.0 / counts[lbl] for lbl in conc_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        collate_fn=partial(collate_fn, pad_token_id=pad_id),
        num_workers=2, pin_memory=True,
    )
    print(f"Skill-specific sampler (concentration labels): {dict(sorted(counts.items()))}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01,
    )
    total_steps  = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    device = next(model.parameters()).device

    print(f"\nFine-tuning for {args.epochs} epochs | {len(train_ds)} train | {len(val_ds)} val")
    print(f"Batch={args.batch_size} | GradAccum={args.grad_accum} | LR={args.lr}")
    print(f"Starting from: {SS_MODEL}\n")

    best_f1 = 0.0
    history = []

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

            # Ordinal auxiliary loss on concentration examples only
            conc_mask = torch.tensor(
                [s == "concentration" for s in batch["skill"]], device=device
            )
            if conc_mask.any():
                logits        = outputs.logits
                answer_pos    = (labels != -100).long().argmax(dim=1)
                batch_idx     = torch.arange(logits.size(0), device=device)
                answer_logits = logits[batch_idx, answer_pos]
                lbl_logits    = answer_logits[:, LABEL_TOKEN_IDS]
                log_probs     = F.log_softmax(lbl_logits.float(), dim=-1)
                soft_labels   = batch["soft_label"].to(device)
                ordinal_loss  = -(soft_labels[conc_mask] * log_probs[conc_mask]).sum(dim=-1).mean()
                step_loss     = step_loss + args.ordinal_lambda * ordinal_loss

            (step_loss / args.grad_accum).backward()
            total_loss += step_loss.item()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()), 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = total_loss / len(train_loader)

        # Validate with predicted cascading — concentration F1 is our target metric
        preds, trues = generate_cascaded_predictions(model, tokenizer, val_ds, device, batch_size=8)
        metrics = compute_metrics(preds, trues)
        conc_f1 = metrics["concentration"]["macro_f1"]

        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_conc_F1={conc_f1:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_conc_f1": conc_f1})

        if conc_f1 > best_f1:
            best_f1 = conc_f1
            model.save_pretrained(f"{OUTPUT_DIR}/best_model")
            tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
            print(f"  --> Saved best model (conc F1={best_f1:.4f})")

    with open(f"{OUTPUT_DIR}/history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nFine-tuning done. Best val concentration F1: {best_f1:.4f}")
    return model, tokenizer


def evaluate(model, tokenizer, features, feature_names, df):
    device = next(model.parameters()).device
    for split in ["val", "test"]:
        ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                   split=split, max_length=768, cascaded=True)
        for oracle in [False, True]:
            preds, trues = generate_cascaded_predictions(
                model, tokenizer, ds, device, batch_size=8, oracle=oracle
            )
            metrics = compute_metrics(preds, trues)
            label = "oracle" if oracle else "predicted"
            print(f"\n{'─'*55}")
            print(f"  {split.upper()} SET — cascaded ({label})")
            print_metrics(metrics)
            with open(f"{OUTPUT_DIR}/{split}_{label}_metrics.json", "w") as f:
                json.dump(metrics, f, indent=2, default=str)


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    if args.eval_only:
        model, tokenizer = load_model_for_eval()
    else:
        model, tokenizer = train(args)

    print("\nEvaluating best checkpoint ...")
    if not args.eval_only:
        # Reload best checkpoint for evaluation
        del model
        torch.cuda.empty_cache()
        model, tokenizer = load_model_for_eval()

    evaluate(model, tokenizer, features, feature_names, df)


if __name__ == "__main__":
    main()
