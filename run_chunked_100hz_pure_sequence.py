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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from run_chunked_imu_models import build_chunk_cache
from run_mindfulness_experiments import CLASS_NAMES, SKILLS, discover_sessions, split_users


class SequenceChunkDataset(Dataset):
    def __init__(self, x, y, indices, augment=False):
        self.x = torch.from_numpy(x[indices]).float()
        self.y = torch.from_numpy(y[indices]).long()
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx].clone()
        if self.augment:
            x = x + torch.randn_like(x) * 0.01
            if torch.rand(()) < 0.15:
                width = min(400, x.shape[-1])
                start = torch.randint(0, x.shape[-1] - width + 1, ()).item()
                x[:, start : start + width] = 0.0
        return x, self.y[idx]


class FullResTCN(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv1d(channels, 48, 15, stride=4, padding=7),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 80, 11, stride=4, padding=5),
            nn.BatchNorm1d(80),
            nn.GELU(),
            nn.Conv1d(80, 112, 9, stride=3, padding=4),
            nn.BatchNorm1d(112),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            self._block(112, 1),
            self._block(112, 2),
            self._block(112, 4),
            self._block(112, 8),
        )
        self.mlp = nn.Sequential(nn.Linear(224, 160), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(160, classes) for _ in range(heads)])

    @staticmethod
    def _block(channels, dilation):
        return nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )

    def forward(self, x):
        z = self.downsample(x)
        for block in self.blocks:
            z = z + block(z)
        pooled = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=1)
        h = self.mlp(pooled)
        return torch.stack([head(h) for head in self.heads], dim=1)


class FullResBiGRUAttention(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(channels, 48, 15, stride=4, padding=7),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 80, 11, stride=4, padding=5),
            nn.BatchNorm1d(80),
            nn.GELU(),
            nn.Conv1d(80, 96, 9, stride=3, padding=4),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(160),
        )
        self.gru = nn.GRU(96, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
        self.attn = nn.Sequential(nn.Linear(192, 96), nn.Tanh(), nn.Linear(96, 1))
        self.mlp = nn.Sequential(nn.Linear(192, 160), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(160, classes) for _ in range(heads)])

    def forward(self, x):
        z = self.front(x).transpose(1, 2)
        z, _ = self.gru(z)
        weights = torch.softmax(self.attn(z), dim=1)
        pooled = torch.sum(z * weights, dim=1)
        h = self.mlp(pooled)
        return torch.stack([head(h) for head in self.heads], dim=1)


class FullResTransformer(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(channels, 64, 15, stride=5, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 96, 11, stride=5, padding=5),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(192),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, 96))
        self.pos = nn.Parameter(torch.zeros(1, 193, 96))
        layer = nn.TransformerEncoderLayer(
            d_model=96,
            nhead=4,
            dim_feedforward=192,
            dropout=0.20,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.mlp = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 160), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(160, classes) for _ in range(heads)])

    def forward(self, x):
        z = self.front(x).transpose(1, 2)
        cls = self.cls.expand(z.size(0), -1, -1)
        z = torch.cat([cls, z], dim=1)
        z = z + self.pos[:, : z.size(1)]
        h = self.mlp(self.encoder(z)[:, 0])
        return torch.stack([head(h) for head in self.heads], dim=1)


def normalize_sequences(x, train_idx):
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x[train_idx].std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def class_weights(y, train_idx, device):
    weights = []
    for head in range(3):
        counts = np.bincount(y[train_idx, head], minlength=3).astype(np.float32)
        counts[counts == 0] = 1.0
        weights.append(torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device))
    return weights


def sampler_weights(y, train_idx):
    inv = []
    for head in range(3):
        counts = np.bincount(y[train_idx, head], minlength=3).astype(np.float32)
        counts[counts == 0] = 1.0
        inv.append(counts.sum() / counts)
    return torch.tensor([float(np.mean([inv[h][y[i, h]] for h in range(3)])) for i in train_idx], dtype=torch.double)


def loss_value(logits, yb, weights, loss_name):
    total = 0.0
    for head in range(3):
        ce = nn.functional.cross_entropy(
            logits[:, head, :],
            yb[:, head],
            weight=weights[head],
            reduction="none",
            label_smoothing=0.03,
        )
        if loss_name == "focal":
            pt = torch.exp(-ce)
            ce = ((1.0 - pt) ** 2.0) * ce
        total = total + ce.mean()
    return total


def evaluate_multihead(y_true, y_pred):
    result = {}
    f1s = []
    accs = []
    for idx, (skill, _) in enumerate(SKILLS):
        f1 = f1_score(y_true[:, idx], y_pred[:, idx], average="macro", labels=[0, 1, 2], zero_division=0)
        acc = accuracy_score(y_true[:, idx], y_pred[:, idx])
        f1s.append(f1)
        accs.append(acc)
        result[skill] = {
            "macro_f1": f1,
            "accuracy": acc,
            "confusion_matrix": confusion_matrix(y_true[:, idx], y_pred[:, idx], labels=[0, 1, 2]).tolist(),
        }
    result["overall_macro_f1_mean"] = float(np.mean(f1s))
    result["overall_accuracy_mean"] = float(np.mean(accs))
    return result


def predict_probs(model, loader, device):
    probs = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.softmax(model(xb.to(device)), dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def aggregate_session_metrics(chunk_rows, test_idx, y, probs):
    selected = chunk_rows.iloc[test_idx].reset_index(drop=True)
    session_probs = {}
    session_y = {}
    for local_idx, row in selected.iterrows():
        sid = row["session_id"]
        session_probs.setdefault(sid, []).append(probs[local_idx])
        session_y[sid] = y[test_idx[local_idx]]
    y_true = []
    y_pred = []
    for sid in sorted(session_probs):
        y_true.append(session_y[sid])
        y_pred.append(np.mean(session_probs[sid], axis=0).argmax(axis=-1))
    return evaluate_multihead(np.asarray(y_true), np.asarray(y_pred))


def train_model(name, model, x, y, chunk_rows, train_idx, val_idx, test_idx, output_dir, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = class_weights(y, train_idx, device)
    train_ds = SequenceChunkDataset(x, y, train_idx, augment=args.augment)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=WeightedRandomSampler(sampler_weights(y, train_idx), num_samples=len(train_idx), replacement=True),
        drop_last=True,
    )
    val_loader = DataLoader(SequenceChunkDataset(x, y, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(SequenceChunkDataset(x, y, test_idx), batch_size=args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    best_state = None
    best_val = -1.0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_value(model(xb), yb, weights, args.loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            total += float(loss.item()) * xb.size(0)
        val_probs = predict_probs(model, val_loader, device)
        val_f1 = evaluate_multihead(y[val_idx], val_probs.argmax(axis=-1))["overall_macro_f1_mean"]
        scheduler.step(val_f1)
        history.append({"epoch": epoch, "train_loss": total / len(train_idx), "validation_macro_f1_mean": val_f1})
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
    torch.save(model.state_dict(), output_dir / f"{name}_best.pt")
    with open(output_dir / f"{name}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    test_probs = predict_probs(model, test_loader, device)
    return {
        "model": name,
        "loss": args.loss,
        "best_validation_macro_f1_mean": best_val,
        "epochs_ran": len(history),
        "chunk_level": evaluate_multihead(y[test_idx], test_probs.argmax(axis=-1)),
        "session_level_mean_chunk_probability": aggregate_session_metrics(chunk_rows, test_idx, y, test_probs),
        "checkpoint": str(output_dir / f"{name}_best.pt"),
        "history": str(output_dir / f"{name}_history.json"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="sbir_final")
    parser.add_argument("--split-csv", default="artifacts/user_session_split.csv")
    parser.add_argument("--source-cache-dir", default="artifacts/chunked_imu_2min_100hz_weighted_ce")
    parser.add_argument("--output-dir", default="artifacts/chunked_imu_2min_100hz_pure_sequence_weighted_ce")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-seconds", type=float, default=120.0)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["weighted_ce", "focal"], default="weighted_ce")
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--models", nargs="+", default=["tcn", "bigru_attention", "transformer_encoder"])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    session_df = pd.read_csv(args.split_csv) if Path(args.split_csv).exists() else discover_sessions(args.data_root)
    if "split" not in session_df:
        session_df["split"] = split_users(session_df, args.seed)
    cache_path = Path(args.source_cache_dir) / f"chunk_cache_{int(args.chunk_seconds)}sec_steps{args.steps}.npz"
    x, _, y, chunk_rows, _ = build_chunk_cache(session_df, cache_path, args.chunk_seconds * 1000.0, args.steps)
    train_idx = np.where(chunk_rows["split"].to_numpy() == "train")[0]
    val_idx = np.where(chunk_rows["split"].to_numpy() == "val")[0]
    test_idx = np.where(chunk_rows["split"].to_numpy() == "test")[0]
    x, mean, std = normalize_sequences(x, train_idx)
    np.savez(output_dir / "normalization_stats.npz", sequence_mean=mean, sequence_std=std)

    factories = {
        "tcn": FullResTCN,
        "bigru_attention": FullResBiGRUAttention,
        "transformer_encoder": FullResTransformer,
    }
    results = []
    for name in args.models:
        print(f"training {name}", flush=True)
        result = train_model(name, factories[name](), x, y, chunk_rows, train_idx, val_idx, test_idx, output_dir, args)
        results.append(result)
        print(
            json.dumps(
                {
                    "model": name,
                    "chunk_macro_f1": result["chunk_level"]["overall_macro_f1_mean"],
                    "session_macro_f1": result["session_level_mean_chunk_probability"]["overall_macro_f1_mean"],
                }
            ),
            flush=True,
        )

    best_chunk = max(results, key=lambda item: item["chunk_level"]["overall_macro_f1_mean"])
    best_session = max(results, key=lambda item: item["session_level_mean_chunk_probability"]["overall_macro_f1_mean"])
    summary = {
        "description": "Pure sequence models on full 100 Hz 2-minute IMU chunks; no extracted feature input.",
        "input_shape": {"chunk_sequence": [6, args.steps]},
        "label_mapping": {"low": "scores 0-3", "medium": "score 4", "high": "score 5"},
        "class_names": CLASS_NAMES,
        "splits": {
            split: {
                "chunks": int((chunk_rows["split"] == split).sum()),
                "sessions": int(chunk_rows.loc[chunk_rows["split"] == split, "session_id"].nunique()),
                "users": int(chunk_rows.loc[chunk_rows["split"] == split, "user_id"].nunique()),
            }
            for split in ["train", "val", "test"]
        },
        "training_tricks": {
            "loss": args.loss,
            "class_weights": "inverse-frequency weights per skill head",
            "weighted_sampler": True,
            "sequence_normalization": "train-only channel z-score over chunks",
            "augmentation": args.augment,
            "label_smoothing": 0.03,
            "gradient_clipping": 3.0,
            "early_stopping": f"patience={args.patience} on validation chunk macro-F1",
        },
        "best_chunk_level_model": best_chunk["model"],
        "best_chunk_level_macro_f1_mean": best_chunk["chunk_level"]["overall_macro_f1_mean"],
        "best_session_level_model": best_session["model"],
        "best_session_level_macro_f1_mean": best_session["session_level_mean_chunk_probability"][
            "overall_macro_f1_mean"
        ],
        "results": results,
    }
    with open(output_dir / "chunked_100hz_pure_sequence_evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        json.dumps(
            {
                "best_chunk_level": [summary["best_chunk_level_model"], summary["best_chunk_level_macro_f1_mean"]],
                "best_session_level": [summary["best_session_level_model"], summary["best_session_level_macro_f1_mean"]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
