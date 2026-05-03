#!/usr/bin/env python3
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from run_mindfulness_experiments import (
    SKILLS,
    SequenceDataset,
    build_cache,
    discover_sessions,
    evaluate_predictions,
    split_users,
)


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        padding = dilation * 3
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=7, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class TCNClassifier(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, 96, kernel_size=9, padding=4),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResidualTCNBlock(96, dilation=1, dropout=0.15),
            ResidualTCNBlock(96, dilation=2, dropout=0.15),
            ResidualTCNBlock(96, dilation=4, dropout=0.20),
            ResidualTCNBlock(96, dilation=8, dropout=0.20),
        )
        self.mlp = nn.Sequential(
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.heads = nn.ModuleList([nn.Linear(128, classes) for _ in range(heads)])

    def forward(self, x):
        z = self.blocks(self.stem(x))
        pooled = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=1)
        h = self.mlp(pooled)
        return torch.stack([head(h) for head in self.heads], dim=1)


class BiGRUAttentionClassifier(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(160)
        self.proj = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=64,
            hidden_size=96,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        self.attn = nn.Sequential(nn.Linear(192, 96), nn.Tanh(), nn.Linear(96, 1))
        self.mlp = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(128, classes) for _ in range(heads)])

    def forward(self, x):
        z = self.proj(self.pool(x)).transpose(1, 2)
        z, _ = self.gru(z)
        weights = torch.softmax(self.attn(z), dim=1)
        pooled = torch.sum(z * weights, dim=1)
        h = self.mlp(pooled)
        return torch.stack([head(h) for head in self.heads], dim=1)


class TransformerClassifier(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, 96, kernel_size=9, stride=4, padding=4),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, 96))
        self.pos = nn.Parameter(torch.zeros(1, 130, 96))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=96,
            nhead=4,
            dim_feedforward=192,
            dropout=0.20,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.mlp = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 128), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(128, classes) for _ in range(heads)])

    def forward(self, x):
        z = self.stem(x).transpose(1, 2)
        cls = self.cls.expand(z.size(0), -1, -1)
        z = torch.cat([cls, z], dim=1)
        z = z + self.pos[:, : z.size(1)]
        h = self.mlp(self.encoder(z)[:, 0])
        return torch.stack([head(h) for head in self.heads], dim=1)


class AugmentedSequenceDataset(SequenceDataset):
    def __init__(self, x, y, indices, jitter_std=0.015, mask_prob=0.20, mask_width=32):
        super().__init__(x, y, indices)
        self.jitter_std = jitter_std
        self.mask_prob = mask_prob
        self.mask_width = mask_width

    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)
        x = x.clone()
        if self.jitter_std > 0:
            x = x + torch.randn_like(x) * self.jitter_std
        if self.mask_prob > 0 and torch.rand(()) < self.mask_prob:
            width = min(self.mask_width, x.shape[-1])
            start = torch.randint(0, x.shape[-1] - width + 1, ()).item()
            x[:, start : start + width] = 0.0
        return x, y


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        ce = nn.functional.cross_entropy(
            logits,
            target,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def normalize_sequences(x, train_idx):
    train = x[train_idx]
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def predict(model, loader, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def class_weights(y, train_idx, device):
    weights = []
    for head in range(y.shape[1]):
        counts = np.bincount(y[train_idx, head], minlength=3).astype(np.float32)
        counts[counts == 0] = 1.0
        weights.append(torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device))
    return weights


def sample_weights(y, train_idx):
    class_inverse = []
    for head in range(y.shape[1]):
        counts = np.bincount(y[train_idx, head], minlength=3).astype(np.float32)
        counts[counts == 0] = 1.0
        class_inverse.append(counts.sum() / counts)
    weights = []
    for idx in train_idx:
        weights.append(float(np.mean([class_inverse[head][y[idx, head]] for head in range(y.shape[1])])))
    return torch.tensor(weights, dtype=torch.double)


def train_one_model(model_name, model, x, y, train_idx, val_idx, test_idx, output_dir, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = class_weights(y, train_idx, device)
    if args.augment:
        train_ds = AugmentedSequenceDataset(
            x,
            y,
            train_idx,
            jitter_std=args.jitter_std,
            mask_prob=args.mask_prob,
            mask_width=args.mask_width,
        )
    else:
        train_ds = SequenceDataset(x, y, train_idx)
    if args.weighted_sampler:
        sampler = WeightedRandomSampler(sample_weights(y, train_idx), num_samples=len(train_idx), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(x, y, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(SequenceDataset(x, y, test_idx), batch_size=args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    best_state = None
    best_val = -1.0
    stale = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            if args.loss == "focal":
                loss = sum(
                    FocalLoss(gamma=args.focal_gamma, weight=weights[head], label_smoothing=args.label_smoothing)(
                        logits[:, head, :], yb[:, head]
                    )
                    for head in range(len(SKILLS))
                )
            else:
                loss = sum(
                    nn.functional.cross_entropy(
                        logits[:, head, :],
                        yb[:, head],
                        weight=weights[head],
                        label_smoothing=args.label_smoothing,
                    )
                    for head in range(len(SKILLS))
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            opt.step()
            total_loss += float(loss.item()) * xb.size(0)

        val_pred = predict(model, val_loader, device)
        val_metrics = evaluate_predictions(y[val_idx], val_pred)
        val_f1 = val_metrics["overall_macro_f1_mean"]
        scheduler.step(val_f1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(len(train_idx), 1),
                "validation_macro_f1_mean": val_f1,
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if val_f1 > best_val:
            best_val = val_f1
            stale = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), output_dir / f"{model_name}_best.pt")
    with open(output_dir / f"{model_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    test_pred = predict(model, test_loader, device)
    result = evaluate_predictions(y[test_idx], test_pred)
    result["model"] = model_name
    result["loss"] = args.loss
    result["weighted_sampler"] = args.weighted_sampler
    result["augmentation"] = args.augment
    result["best_validation_macro_f1_mean"] = best_val
    result["epochs_ran"] = len(history)
    result["checkpoint"] = str(output_dir / f"{model_name}_best.pt")
    result["history"] = str(output_dir / f"{model_name}_history.json")
    return result


def load_split_dataframe(args):
    split_path = Path(args.split_csv)
    if split_path.exists():
        return pd.read_csv(split_path)
    df = discover_sessions(args.data_root)
    df["split"] = split_users(df, args.seed)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="sbir_final")
    parser.add_argument("--split-csv", default="artifacts/user_session_split.csv")
    parser.add_argument("--source-output-dir", default="artifacts")
    parser.add_argument("--output-dir", default="artifacts/alternative_deep_models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["weighted_ce", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--weighted-sampler", action="store_true", default=True)
    parser.add_argument("--no-weighted-sampler", dest="weighted_sampler", action="store_false")
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--jitter-std", type=float, default=0.01)
    parser.add_argument("--mask-prob", type=float, default=0.15)
    parser.add_argument("--mask-width", type=int, default=24)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_split_dataframe(args)
    cache_path = Path(args.source_output_dir) / f"sensor_cache_steps{args.steps}.npz"
    x, _, _ = build_cache(df, cache_path, args.steps)
    labels = df[["concentration_label", "clarity_label", "equanimity_label"]].to_numpy(dtype=np.int64)
    train_idx = np.where(df["split"].to_numpy() == "train")[0]
    val_idx = np.where(df["split"].to_numpy() == "val")[0]
    test_idx = np.where(df["split"].to_numpy() == "test")[0]
    x, mean, std = normalize_sequences(x, train_idx)
    np.savez(output_dir / "normalization_stats.npz", mean=mean, std=std)

    model_factories = {
        "tcn": TCNClassifier,
        "bigru_attention": BiGRUAttentionClassifier,
        "transformer_encoder": TransformerClassifier,
    }
    results = []
    for model_name, factory in model_factories.items():
        print(f"training {model_name}", flush=True)
        result = train_one_model(model_name, factory(), x, labels, train_idx, val_idx, test_idx, output_dir, args)
        results.append(result)
        print(
            json.dumps(
                {
                    "model": model_name,
                    "test_macro_f1_mean": result["overall_macro_f1_mean"],
                    "best_validation_macro_f1_mean": result["best_validation_macro_f1_mean"],
                }
            ),
            flush=True,
        )

    summary = {
        "description": "Alternative deep sequence models for post-session low/medium/high classification.",
        "models": list(model_factories.keys()),
        "n_sessions": int(len(df)),
        "n_users": int(df["user_id"].nunique()),
        "splits": {
            split: {
                "sessions": int((df["split"] == split).sum()),
                "users": int(df.loc[df["split"] == split, "user_id"].nunique()),
            }
            for split in ["train", "val", "test"]
        },
        "label_mapping": {"low": "scores 0-3", "medium": "score 4", "high": "score 5"},
        "input_shape": {
            "per_session": [6, args.steps],
            "channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"],
            "batch_tensor": ["batch_size", 6, args.steps],
        },
        "training_tricks": {
            "loss": args.loss,
            "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
            "class_weights": "inverse-frequency weights per skill head",
            "weighted_sampler": args.weighted_sampler,
            "normalization": "channel-wise z-score using train split only",
            "augmentation": {
                "enabled": args.augment,
                "gaussian_jitter_std": args.jitter_std,
                "time_mask_probability": args.mask_prob,
                "time_mask_width": args.mask_width,
            },
            "label_smoothing": args.label_smoothing,
            "early_stopping": f"patience={args.patience} on validation macro-F1",
            "gradient_clipping": 3.0,
            "lr_scheduler": "ReduceLROnPlateau on validation macro-F1",
        },
        "normalization_stats": str(output_dir / "normalization_stats.npz"),
        "results": results,
    }
    best = max(results, key=lambda item: item["overall_macro_f1_mean"])
    summary["best_model"] = best["model"]
    summary["best_test_macro_f1_mean"] = best["overall_macro_f1_mean"]
    with open(output_dir / "alternative_deep_evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"best_model": summary["best_model"], "best_test_macro_f1_mean": summary["best_test_macro_f1_mean"]}, indent=2))


if __name__ == "__main__":
    main()
