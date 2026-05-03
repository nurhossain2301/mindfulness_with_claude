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
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from run_mindfulness_experiments import build_cache, discover_sessions, evaluate_predictions, split_users


class FeatureDataset(Dataset):
    def __init__(self, x, features, y, indices, augment=False):
        self.x = torch.from_numpy(x[indices]).float()
        self.features = torch.from_numpy(features[indices]).float()
        self.y = torch.from_numpy(y[indices]).long()
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx].clone()
        if self.augment:
            x = x + torch.randn_like(x) * 0.01
            if torch.rand(()) < 0.15:
                width = min(24, x.shape[-1])
                start = torch.randint(0, x.shape[-1] - width + 1, ()).item()
                x[:, start : start + width] = 0.0
        return x, self.features[idx], self.y[idx]


class FeatureMLP(nn.Module):
    def __init__(self, n_features, heads=3, classes=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.heads = nn.ModuleList([nn.Linear(128, classes) for _ in range(heads)])

    def forward(self, x, features):
        h = self.encoder(features)
        return torch.stack([head(h) for head in self.heads], dim=1)


class HybridCNNFeature(nn.Module):
    def __init__(self, n_features, channels=6, heads=3, classes=3):
        super().__init__()
        self.sensor = nn.Sequential(
            nn.Conv1d(channels, 64, 9, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 96, 7, padding=3),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(96, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.features = nn.Sequential(nn.Linear(n_features, 96), nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.20))
        self.fusion = nn.Sequential(nn.Linear(352, 160), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(160, classes) for _ in range(heads)])

    def forward(self, x, features):
        z = self.sensor(x)
        z = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=1)
        f = self.features(features)
        h = self.fusion(torch.cat([z, f], dim=1))
        return torch.stack([head(h) for head in self.heads], dim=1)


def normalize_sequences(x, train_idx):
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x[train_idx].std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32)


def normalize_features(features, train_idx):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_features = imputer.fit_transform(features[train_idx])
    scaler.fit(train_features)
    return scaler.transform(imputer.transform(features)).astype(np.float32)


def class_weights(y, train_idx, device):
    weights = []
    for head in range(y.shape[1]):
        counts = np.bincount(y[train_idx, head], minlength=3).astype(np.float32)
        counts[counts == 0] = 1.0
        weights.append(torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device))
    return weights


def sampler_weights(y, train_idx):
    inv = []
    for head in range(y.shape[1]):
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


def predict(model, loader, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, fb, _ in loader:
            preds.append(model(xb.to(device), fb.to(device)).argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_model(name, model, x, features, y, train_idx, val_idx, test_idx, output_dir, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = class_weights(y, train_idx, device)
    train_ds = FeatureDataset(x, features, y, train_idx, augment=args.augment)
    sampler = WeightedRandomSampler(sampler_weights(y, train_idx), num_samples=len(train_idx), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(FeatureDataset(x, features, y, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(FeatureDataset(x, features, y, test_idx), batch_size=args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    best_state = None
    best_val = -1.0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, fb, yb in train_loader:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_value(model(xb, fb), yb, weights, args.loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            total += float(loss.item()) * xb.size(0)
        val_pred = predict(model, val_loader, device)
        val_f1 = evaluate_predictions(y[val_idx], val_pred)["overall_macro_f1_mean"]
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
    result = evaluate_predictions(y[test_idx], predict(model, test_loader, device))
    result.update(
        {
            "model": name,
            "loss": args.loss,
            "best_validation_macro_f1_mean": best_val,
            "epochs_ran": len(history),
            "checkpoint": str(output_dir / f"{name}_best.pt"),
        }
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="sbir_final")
    parser.add_argument("--split-csv", default="artifacts/user_session_split.csv")
    parser.add_argument("--source-output-dir", default="artifacts")
    parser.add_argument("--output-dir", default="artifacts/deep_trick_models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["weighted_ce", "focal"], default="weighted_ce")
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.split_csv) if Path(args.split_csv).exists() else discover_sessions(args.data_root)
    if "split" not in df:
        df["split"] = split_users(df, args.seed)
    x, features, feature_names = build_cache(df, Path(args.source_output_dir) / f"sensor_cache_steps{args.steps}.npz", args.steps)
    labels = df[["concentration_label", "clarity_label", "equanimity_label"]].to_numpy(dtype=np.int64)
    train_idx = np.where(df["split"].to_numpy() == "train")[0]
    val_idx = np.where(df["split"].to_numpy() == "val")[0]
    test_idx = np.where(df["split"].to_numpy() == "test")[0]
    x = normalize_sequences(x, train_idx)
    features = normalize_features(features, train_idx)

    models = {
        "feature_mlp": FeatureMLP(features.shape[1]),
        "hybrid_cnn_feature": HybridCNNFeature(features.shape[1]),
    }
    results = []
    for name, model in models.items():
        print(f"training {name}", flush=True)
        result = train_model(name, model, x, features, labels, train_idx, val_idx, test_idx, output_dir, args)
        results.append(result)
        print(json.dumps({"model": name, "test_macro_f1_mean": result["overall_macro_f1_mean"]}), flush=True)

    best = max(results, key=lambda item: item["overall_macro_f1_mean"])
    summary = {
        "description": "Deep models using imbalance tricks plus statistical sensor features.",
        "input_shape": {
            "sequence_per_session": [6, args.steps],
            "feature_vector_per_session": int(features.shape[1]),
            "sequence_channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"],
        },
        "feature_names": feature_names,
        "training_tricks": {
            "sequence_normalization": "train-only channel z-score",
            "feature_normalization": "median imputation plus train-only standard scaling",
            "loss": args.loss,
            "class_weights": "inverse-frequency weights per skill head",
            "weighted_sampler": True,
            "augmentation": args.augment,
            "label_smoothing": 0.03,
            "gradient_clipping": 3.0,
            "early_stopping": f"patience={args.patience} on validation macro-F1",
        },
        "best_model": best["model"],
        "best_test_macro_f1_mean": best["overall_macro_f1_mean"],
        "results": results,
    }
    with open(output_dir / "deep_trick_evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"best_model": best["model"], "best_test_macro_f1_mean": best["overall_macro_f1_mean"]}, indent=2))


if __name__ == "__main__":
    main()
