"""
Hierarchical 100Hz IMU Encoder — train and evaluate.

Processes full-resolution 100Hz session data via a two-level architecture:
  Level 1 (WindowEncoder):  shared CNN encodes each 5-second window (500 steps)
  Level 2 (AttentionAgg):   soft attention pools ~96 window embeddings → session vector

vs the 512-step encoder: 96× more temporal resolution, captures sub-second dynamics
(micro-movements, tremors, brief postural events) that 1Hz resampling discards.

Loss: skill-specific (Option A) — ordinal+balanced for concentration, vanilla CE
for clarity/equanimity — matching the strategy that beat vanilla LoRA.

Prerequisites:
    python -m imu_encoder.build_100hz_cache   (builds artifacts/imu_session_100hz.npz)

Usage:
    python run_imu_encoder_100hz.py
    python run_imu_encoder_100hz.py --epochs 80 --lr 5e-4
    python run_imu_encoder_100hz.py --eval_only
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

from imu_encoder.model_100hz  import HierarchicalIMU
from imu_encoder.dataset_100hz import IMU100HzDataset, load_100hz_data
from imu_encoder.dataset       import SKILLS

NPZ_100HZ  = "artifacts/imu_session_100hz.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
OUTPUT_DIR = "artifacts/imu_encoder_100hz"
LABEL_NAMES = ["low", "medium", "high"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",         type=int,   default=100)
    p.add_argument("--lr",             type=float, default=1e-3)
    p.add_argument("--batch_size",     type=int,   default=32)
    p.add_argument("--weight_decay",   type=float, default=1e-4)
    p.add_argument("--win_dim",        type=int,   default=128)
    p.add_argument("--pooling",        type=str,   default="attention",
                   choices=["attention", "meanmax"])
    p.add_argument("--dropout",        type=float, default=0.3)
    p.add_argument("--ordinal_lambda", type=float, default=0.5)
    p.add_argument("--scheduler",      type=str,   default="onecycle",
                   choices=["onecycle", "plateau"],
                   help="LR scheduler: onecycle (aggressive) or plateau (patient)")
    p.add_argument("--patience",       type=int,   default=20,
                   help="Epochs without improvement before ReduceLROnPlateau steps down")
    p.add_argument("--augment",        action="store_true",
                   help="Enable train-time augmentation (Gaussian noise + window masking)")
    p.add_argument("--noise_std",      type=float, default=0.05)
    p.add_argument("--mask_rate",      type=float, default=0.15)
    p.add_argument("--output_dir",     type=str,   default=OUTPUT_DIR)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--eval_only",      action="store_true")
    return p.parse_args()


def set_seed(seed: int):
    import random; random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_concentration_sampler(dataset: IMU100HzDataset) -> WeightedRandomSampler:
    from collections import Counter
    labels  = [int(dataset.df.iloc[i]["concentration_label"]) for i in range(len(dataset))]
    counts  = Counter(labels)
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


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
    bar = "=" * 54
    print(f"\n{bar}")
    if tag: print(f"  {tag}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(bar)
    for s in SKILLS:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
        for r, row in enumerate(m["confusion_matrix"]):
            print(f"    [{LABEL_NAMES[r]:6s}] {row}")
    print(bar)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}
    for batch in loader:
        x_raw = batch["x_raw"].to(device)
        pre   = batch["pre"].to(device)
        mask  = batch["mask"].to(device)
        logits = model(x_raw, pre, mask)
        for s in SKILLS:
            all_preds[s].extend(logits[s].argmax(-1).cpu().tolist())
            all_true[s].extend(batch["labels"][s])
    return compute_metrics(all_preds, all_true)


def train(args):
    set_seed(args.seed)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not Path(NPZ_100HZ).exists():
        print(f"Cache not found: {NPZ_100HZ}")
        print("Building 100Hz cache (this takes a few minutes) ...")
        from imu_encoder.build_100hz_cache import build_cache
        build_cache(CSV_PATH, NPZ_100HZ, steps=96 * 500, max_ms=500_000)

    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)
    train_ds = IMU100HzDataset(x, pre, df, "train",
                               augment=args.augment,
                               noise_std=args.noise_std,
                               mask_rate=args.mask_rate)
    val_ds   = IMU100HzDataset(x, pre, df, "val")
    test_ds  = IMU100HzDataset(x, pre, df, "test")

    sampler = make_concentration_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    model = HierarchicalIMU(win_dim=args.win_dim, dropout=args.dropout,
                            pooling=args.pooling).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    if args.scheduler == "onecycle":
        total_steps  = args.epochs * len(train_loader)
        warmup_steps = int(0.06 * total_steps)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, total_steps=total_steps,
            pct_start=warmup_steps / total_steps, anneal_strategy="cos",
        )
        step_sched_every = "batch"
    else:  # plateau
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5,
            patience=args.patience, min_lr=1e-6,
        )
        step_sched_every = "epoch"

    aug_str = f"noise={args.noise_std} mask={args.mask_rate}" if args.augment else "none"
    print(f"\nTraining {args.epochs} epochs | "
          f"train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}")
    print(f"Batch={args.batch_size} | LR={args.lr} | wd={args.weight_decay} | "
          f"scheduler={args.scheduler} | win_dim={args.win_dim} | "
          f"dropout={args.dropout} | augment={aug_str}\n")

    best_f1, best_epoch = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss, n_batches = 0.0, 0

        for batch in train_loader:
            x_raw  = batch["x_raw"].to(device)
            pre    = batch["pre"].to(device)
            mask   = batch["mask"].to(device)
            labels = {s: batch["labels"][s].to(device) for s in SKILLS}
            soft   = {s: batch["soft"][s].to(device)   for s in SKILLS}

            logits = model(x_raw, pre, mask)

            loss = sum(F.cross_entropy(logits[s], labels[s])
                       for s in ["clarity", "equanimity"])
            loss += F.cross_entropy(logits["concentration"], labels["concentration"])
            log_p = F.log_softmax(logits["concentration"], dim=-1)
            loss  += args.ordinal_lambda * -(soft["concentration"] * log_p).sum(-1).mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step_sched_every == "batch":
                sched.step()

            epoch_loss += loss.item()
            n_batches  += 1

        val_metrics = evaluate(model, val_loader, device)
        val_f1 = val_metrics["overall_macro_f1"]
        if step_sched_every == "epoch":
            sched.step(val_f1)
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"loss={epoch_loss/n_batches:.4f} | val_macro_F1={val_f1:.4f} | lr={cur_lr:.2e}", end="")

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            torch.save(model.state_dict(), f"{args.output_dir}/best_model.pt")
            print(f"  --> Saved best (F1={best_f1:.4f})")
        else:
            print()

    print(f"\nDone. Best val macro F1: {best_f1:.4f} at epoch {best_epoch}")


def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)

    model = HierarchicalIMU(win_dim=args.win_dim, dropout=args.dropout,
                            pooling=args.pooling).to(device)
    model.load_state_dict(torch.load(f"{args.output_dir}/best_model.pt", map_location=device))

    results = {}
    for split, ds in [("val",  IMU100HzDataset(x, pre, df, "val")),
                      ("test", IMU100HzDataset(x, pre, df, "test"))]:
        loader  = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        metrics = evaluate(model, loader, device)
        print_metrics(metrics, tag=f"{split.upper()} — Hierarchical 100Hz IMU Encoder [{args.output_dir}]")
        results[split] = metrics
        with open(f"{args.output_dir}/{split}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_dir}/")

    t = results["test"]
    print("\n--- vs baselines (test) ---")
    print(f"  100Hz hierarchical:              overall={t['overall_macro_f1']:.4f}  "
          f"conc={t['concentration']['macro_f1']:.4f}  "
          f"clarity={t['clarity']['macro_f1']:.4f}  "
          f"equan={t['equanimity']['macro_f1']:.4f}")
    print(f"  512-step encoder (this run):     see artifacts/imu_encoder/")
    print(f"  Skill-specific LoRA (best LLM):  overall=0.6475  "
          f"conc=0.5859  clarity=0.6790  equan=0.6778")


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        train(args)
    print("\nEvaluating best checkpoint ...")
    run_eval(args)


if __name__ == "__main__":
    main()
