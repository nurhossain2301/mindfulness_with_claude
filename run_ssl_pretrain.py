"""
Self-supervised pre-training for the multi-scale 100 Hz IMU encoder.

Trains BERT-style masked window modelling on the unlabelled raw signal of the
train-split sessions. Saves a checkpoint that `run_imu_multiscale.py --ssl_init`
can consume to warm-start the three window encoders before downstream fine-tuning.

No labels are read anywhere in this script — only `x_raw` from the 100 Hz cache.

Usage:
    python run_ssl_pretrain.py
    python run_ssl_pretrain.py --epochs 60 --batch_size 32 --mask_prob 0.15
    python run_ssl_pretrain.py --splits train val   # include val sessions as unlabelled data
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from imu_encoder.dataset_100hz import load_100hz_data
from imu_encoder.ssl_pretrain  import (
    MultiScaleSSL, IMU100HzSSLDataset, SCALE_CONFIG,
)


NPZ_100HZ  = "artifacts/imu_session_100hz.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
OUTPUT_DIR = "artifacts/ssl_multiscale"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",       type=int,   default=60)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--mask_prob",    type=float, default=0.15)
    p.add_argument("--noise_std",    type=float, default=0.05,
                   help="Additive Gaussian noise on raw signal during pretraining "
                        "(set 0 to disable)")
    p.add_argument("--n_heads",      type=int,   default=4)
    p.add_argument("--n_layers",     type=int,   default=2)
    p.add_argument("--warmup_frac",  type=float, default=0.06)
    p.add_argument("--splits",       type=str, nargs="+", default=["train"],
                   choices=["train", "val", "test"],
                   help="Which session splits to use as unlabelled SSL data. "
                        "Default 'train' — set to 'train val' to also use val sessions.")
    p.add_argument("--output_dir",   type=str,   default=OUTPUT_DIR)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--num_workers",  type=int,   default=4)
    return p.parse_args()


def set_seed(seed: int):
    import random; random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output: {args.output_dir}")

    if not Path(NPZ_100HZ).exists():
        print(f"Cache not found: {NPZ_100HZ}")
        from imu_encoder.build_100hz_cache import build_cache
        build_cache(CSV_PATH, NPZ_100HZ, steps=96 * 500, max_ms=500_000)

    x, _, df = load_100hz_data(NPZ_100HZ, CSV_PATH)
    print(f"Loaded {len(df)} sessions  ({df['split'].value_counts().to_dict()})")

    train_ds = IMU100HzSSLDataset(x, df, splits=tuple(args.splits))
    print(f"SSL data: {len(train_ds)} sessions  (splits={args.splits})")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )

    model = MultiScaleSSL(
        mask_prob=args.mask_prob, n_heads=args.n_heads, n_layers=args.n_layers,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")
    for name, cfg in SCALE_CONFIG.items():
        print(f"  scale={name:5s}  n_win={cfg['n_win']:3d}  w={cfg['w']:4d}  dim={cfg['dim']}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps  = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    best_loss = float("inf")
    print(f"\nPretraining {args.epochs} epochs  | batch={args.batch_size}  "
          f"| lr={args.lr}  | mask={args.mask_prob}  | noise={args.noise_std}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        ep_total, ep_s, ep_m, ep_l, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        for x_raw in train_loader:
            x_raw = x_raw.to(device, non_blocking=True)
            if args.noise_std > 0:
                x_raw = x_raw + torch.randn_like(x_raw) * args.noise_std

            out = model(x_raw)
            loss = out["loss"]
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sched.step()

            ep_total += loss.item()
            ep_s     += out["loss_small"].item()
            ep_m     += out["loss_mid"].item()
            ep_l     += out["loss_large"].item()
            n_batches += 1

        cur_lr = optimizer.param_groups[0]["lr"]
        ep_total /= n_batches
        ep_s     /= n_batches
        ep_m     /= n_batches
        ep_l     /= n_batches
        dt = time.time() - t0
        history.append({"epoch": epoch, "loss": ep_total,
                        "loss_small": ep_s, "loss_mid": ep_m, "loss_large": ep_l,
                        "lr": cur_lr})
        print(f"Epoch {epoch:03d}/{args.epochs} | loss={ep_total:.4f} "
              f"(s={ep_s:.4f} m={ep_m:.4f} l={ep_l:.4f}) "
              f"| lr={cur_lr:.2e} | {dt:.1f}s",
              end="")

        if ep_total < best_loss:
            best_loss = ep_total
            torch.save({"encoders": model.encoder_state_dicts(),
                        "epoch":   epoch,
                        "loss":    ep_total,
                        "args":    vars(args)},
                       f"{args.output_dir}/best.pt")
            print(f"  --> Saved best (loss={best_loss:.4f})")
        else:
            print()

    # Always save final state too — sometimes a slightly later epoch transfers better
    torch.save({"encoders": model.encoder_state_dicts(),
                "epoch":   args.epochs,
                "loss":    ep_total,
                "args":    vars(args)},
               f"{args.output_dir}/final.pt")
    with open(f"{args.output_dir}/history.json", "w") as f:
        json.dump({"history": history, "args": vars(args),
                   "best_loss": best_loss}, f, indent=2)
    print(f"\nDone. Best train SSL loss: {best_loss:.4f}")
    print(f"Saved: {args.output_dir}/best.pt  +  final.pt")
    print(f"Downstream:  python run_imu_multiscale.py --ssl_init {args.output_dir}/best.pt --output_dir artifacts/imu_multiscale_ssl")


if __name__ == "__main__":
    main()
