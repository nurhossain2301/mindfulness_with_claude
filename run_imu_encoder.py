"""
Raw IMU Dual Encoder — train and evaluate.

Dual-branch 1D residual CNN that reads raw IMU time-series (6 channels × 512 steps)
directly, bypassing the 74 hand-crafted statistical features used by the LLM pipeline.

Architecture: separate accelerometer and gyroscope branches → fusion → 3 skill heads.
Loss: skill-specific (Option A) — ordinal+balanced for concentration, vanilla CE for
clarity/equanimity — matching the best LLM strategy.

Usage:
    python run_imu_encoder.py                     # default: 100 epochs
    python run_imu_encoder.py --epochs 50 --lr 5e-4
    python run_imu_encoder.py --eval_only
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from imu_encoder.model   import DualEncoderIMU
from imu_encoder.dataset import IMURawDataset, load_raw_data, SKILLS

NPZ_PATH   = "artifacts/sensor_cache_steps512.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
OUTPUT_DIR = "artifacts/imu_encoder"

LABEL_NAMES = ["low", "medium", "high"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",         type=int,   default=100)
    p.add_argument("--lr",             type=float, default=1e-3)
    p.add_argument("--batch_size",     type=int,   default=64)
    p.add_argument("--weight_decay",   type=float, default=1e-4)
    p.add_argument("--embed_dim",      type=int,   default=256)
    p.add_argument("--dropout",        type=float, default=0.3)
    p.add_argument("--ordinal_lambda", type=float, default=0.5,
                   help="Weight of ordinal auxiliary loss for concentration")
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--eval_only",      action="store_true")
    return p.parse_args()


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_concentration_sampler(dataset: IMURawDataset) -> WeightedRandomSampler:
    """Balance concentration labels in each batch (mirror of LLM skill-specific strategy)."""
    from collections import Counter
    conc_labels = [int(dataset.df.iloc[i]["concentration_label"]) for i in range(len(dataset))]
    counts = Counter(conc_labels)
    weights = [1.0 / counts[lbl] for lbl in conc_labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def compute_metrics(all_preds: dict, all_true: dict) -> dict:
    metrics = {}
    f1s = []
    for s in SKILLS:
        f1  = f1_score(all_true[s], all_preds[s], average="macro", zero_division=0)
        acc = accuracy_score(all_true[s], all_preds[s])
        cm  = confusion_matrix(all_true[s], all_preds[s], labels=[0, 1, 2])
        metrics[s] = {"macro_f1": float(f1), "accuracy": float(acc),
                      "confusion_matrix": cm.tolist()}
        f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(f1s))
    return metrics


def print_metrics(metrics: dict, tag: str = ""):
    bar = "=" * 52
    print(f"\n{bar}")
    if tag:
        print(f"  {tag}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(bar)
    for s in SKILLS:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
        for r_idx, row in enumerate(m["confusion_matrix"]):
            print(f"    [{LABEL_NAMES[r_idx]:6s}] {row}")
    print(bar)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_preds = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}
    for batch in loader:
        x_raw = batch["x_raw"].to(device)
        pre   = batch["pre"].to(device)
        logits = model(x_raw, pre)
        for s in SKILLS:
            preds = logits[s].argmax(dim=-1).cpu().numpy()
            all_preds[s].extend(preds.tolist())
            all_true[s].extend(batch["labels"][s])
    return compute_metrics(all_preds, all_true)


def train(args):
    set_seed(args.seed)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    x, pre, df = load_raw_data(NPZ_PATH, CSV_PATH)
    train_ds = IMURawDataset(x, pre, df, "train")
    val_ds   = IMURawDataset(x, pre, df, "val")
    test_ds  = IMURawDataset(x, pre, df, "test")

    sampler = make_concentration_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    model = DualEncoderIMU(embed_dim=args.embed_dim, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(0.06 * total_steps)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        total_steps=total_steps,
        pct_start=warmup_steps / total_steps,
        anneal_strategy="cos",
    )

    print(f"\nTraining {args.epochs} epochs | "
          f"train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}")
    print(f"Batch={args.batch_size} | LR={args.lr} | embed_dim={args.embed_dim} | "
          f"ordinal_λ={args.ordinal_lambda}\n")

    best_f1    = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        for batch in train_loader:
            x_raw  = batch["x_raw"].to(device)
            pre    = batch["pre"].to(device)
            labels = {s: batch["labels"][s].to(device) for s in SKILLS}
            soft   = {s: batch["soft"][s].to(device)   for s in SKILLS}

            logits = model(x_raw, pre)

            # Vanilla CE for clarity + equanimity
            loss = sum(
                F.cross_entropy(logits[s], labels[s])
                for s in ["clarity", "equanimity"]
            )

            # Concentration: CE + ordinal soft-label auxiliary loss
            loss += F.cross_entropy(logits["concentration"], labels["concentration"])
            log_probs = F.log_softmax(logits["concentration"], dim=-1)
            ordinal_loss = -(soft["concentration"] * log_probs).sum(dim=-1).mean()
            loss += args.ordinal_lambda * ordinal_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches  += 1

        val_metrics = evaluate(model, val_loader, device)
        val_f1 = val_metrics["overall_macro_f1"]
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"loss={epoch_loss/n_batches:.4f} | val_macro_F1={val_f1:.4f}", end="")

        if val_f1 > best_f1:
            best_f1    = val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), f"{OUTPUT_DIR}/best_model.pt")
            print(f"  --> Saved best (F1={best_f1:.4f})")
        else:
            print()

    print(f"\nTraining done. Best val macro F1: {best_f1:.4f} at epoch {best_epoch}")
    return best_f1


def evaluate_checkpoint(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, pre, df = load_raw_data(NPZ_PATH, CSV_PATH)

    model = DualEncoderIMU(embed_dim=args.embed_dim, dropout=args.dropout).to(device)
    model.load_state_dict(torch.load(f"{OUTPUT_DIR}/best_model.pt", map_location=device))
    print(f"Loaded checkpoint from {OUTPUT_DIR}/best_model.pt")

    results = {}
    for split, ds in [("val",  IMURawDataset(x, pre, df, "val")),
                      ("test", IMURawDataset(x, pre, df, "test"))]:
        loader  = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        metrics = evaluate(model, loader, device)
        print_metrics(metrics, tag=f"{split.upper()} — Raw IMU Dual Encoder")
        results[split] = metrics
        with open(f"{OUTPUT_DIR}/{split}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    with open(f"{OUTPUT_DIR}/summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR}/")
    return results


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        train(args)

    print("\nEvaluating best checkpoint ...")
    results = evaluate_checkpoint(args)

    # Quick comparison header
    print("\n--- vs LLM baselines (test) ---")
    t = results["test"]
    print(f"  Raw IMU encoder: overall={t['overall_macro_f1']:.4f}  "
          f"conc={t['concentration']['macro_f1']:.4f}  "
          f"clarity={t['clarity']['macro_f1']:.4f}  "
          f"equan={t['equanimity']['macro_f1']:.4f}")
    print(f"  Skill-specific LoRA (best LLM): overall=0.6475  "
          f"conc=0.5859  clarity=0.6790  equan=0.6778")
    print(f"  Zero-shot CoT+SkillLoRA:         overall=0.6561  "
          f"conc=0.6066  clarity=0.7050  equan=0.6566")


if __name__ == "__main__":
    main()
