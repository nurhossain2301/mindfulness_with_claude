#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from run_mindfulness_experiments import (
    CLASS_NAMES,
    SKILLS,
    build_cache,
    discover_sessions,
    feature_stats,
    load_sensor_json,
    resample_sensor,
    split_users,
)
from run_deep_trick_models import FeatureMLP, HybridCNNFeature


SKILL_LABEL_COLS = ["concentration_label", "clarity_label", "equanimity_label"]


class ChunkDataset(Dataset):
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
                width = min(16, x.shape[-1])
                start = torch.randint(0, x.shape[-1] - width + 1, ()).item()
                x[:, start : start + width] = 0.0
        return x, self.features[idx], self.y[idx]


class FeatureWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x, features):
        return self.base_model(x, features)


class FullResolutionChunkCNN(nn.Module):
    def __init__(self, n_features, channels=6, heads=3, classes=3):
        super().__init__()
        self.sensor = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=11, stride=4, padding=5),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=9, stride=3, padding=4),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Conv1d(96, 128, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Conv1d(128, 160, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(160),
            nn.GELU(),
        )
        self.features = nn.Sequential(nn.Linear(n_features, 96), nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.20))
        self.fusion = nn.Sequential(nn.Linear(416, 192), nn.GELU(), nn.Dropout(0.30))
        self.heads = nn.ModuleList([nn.Linear(192, classes) for _ in range(heads)])

    def forward(self, x, features):
        z = self.sensor(x)
        pooled = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=1)
        f = self.features(features)
        h = self.fusion(torch.cat([pooled, f], dim=1))
        return torch.stack([head(h) for head in self.heads], dim=1)


def slice_sensor(arr, start_ms, end_ms):
    if arr.shape[0] == 0:
        return arr
    t = arr[:, 0]
    return arr[(t >= start_ms) & (t < end_ms)]


def sensor_duration_ms(accel, gyro, fallback_seconds):
    max_time = 0.0
    if accel.shape[0] > 0:
        max_time = max(max_time, float(np.nanmax(accel[:, 0])))
    if gyro.shape[0] > 0:
        max_time = max(max_time, float(np.nanmax(gyro[:, 0])))
    fallback = pd.to_numeric(fallback_seconds, errors="coerce")
    if np.isfinite(fallback):
        max_time = max(max_time, float(fallback) * 1000.0)
    return max(max_time, 1.0)


def build_chunk_cache(session_df, cache_path, chunk_ms, steps):
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        return (
            cached["x"],
            cached["features"],
            cached["labels"],
            pd.DataFrame(cached["chunk_rows"].tolist()),
            cached["feature_names"].tolist(),
        )

    xs = []
    feature_rows = []
    labels = []
    chunk_rows = []
    feature_names = None
    for session_index, row in session_df.reset_index(drop=True).iterrows():
        accel = load_sensor_json(row["accelerometer_path"], "accelerometer")
        gyro = load_sensor_json(row["gyroscope_path"], "gyroscope")
        duration_ms = sensor_duration_ms(accel, gyro, row.get("session_time_seconds", ""))
        n_chunks = max(1, int(np.ceil(duration_ms / chunk_ms)))
        for chunk_idx in range(n_chunks):
            start = chunk_idx * chunk_ms
            end = min((chunk_idx + 1) * chunk_ms, duration_ms + 1.0)
            accel_chunk = slice_sensor(accel, start, end)
            gyro_chunk = slice_sensor(gyro, start, end)
            if accel_chunk.shape[0] == 0 and gyro_chunk.shape[0] == 0:
                continue
            seq = np.concatenate([resample_sensor(accel_chunk, steps), resample_sensor(gyro_chunk, steps)], axis=1)
            feats = {}
            feats.update(feature_stats(accel_chunk, "accel"))
            feats.update(feature_stats(gyro_chunk, "gyro"))
            for col in ["session_time_seconds", "pre_concentration", "pre_clarity", "pre_equanimity"]:
                feats[col] = pd.to_numeric(row.get(col, np.nan), errors="coerce")
            feats["chunk_start_seconds"] = start / 1000.0
            feats["chunk_end_seconds"] = end / 1000.0
            feats["chunk_index"] = chunk_idx
            feats["chunk_fraction"] = chunk_idx / max(n_chunks - 1, 1)
            if feature_names is None:
                feature_names = sorted(feats.keys())
            xs.append(seq.T)
            feature_rows.append([feats.get(name, np.nan) for name in feature_names])
            labels.append([int(row[col]) for col in SKILL_LABEL_COLS])
            chunk_rows.append(
                {
                    "chunk_id": f"{row['session_id']}_{chunk_idx:03d}",
                    "session_index": int(session_index),
                    "session_id": row["session_id"],
                    "user_id": row["user_id"],
                    "split": row["split"],
                    "chunk_index": int(chunk_idx),
                    "chunk_start_seconds": start / 1000.0,
                    "chunk_end_seconds": end / 1000.0,
                    "concentration_label": int(row["concentration_label"]),
                    "clarity_label": int(row["clarity_label"]),
                    "equanimity_label": int(row["equanimity_label"]),
                }
            )

    x = np.stack(xs).astype(np.float32)
    features = np.asarray(feature_rows, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    np.savez_compressed(
        cache_path,
        x=x,
        features=features,
        labels=labels,
        chunk_rows=np.asarray(chunk_rows, dtype=object),
        feature_names=np.asarray(feature_names, dtype=object),
    )
    return x, features, labels, pd.DataFrame(chunk_rows), feature_names


def normalize_sequences(x, train_idx):
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x[train_idx].std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def normalize_features(features, train_idx):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train = imputer.fit_transform(features[train_idx])
    scaler.fit(train)
    return scaler.transform(imputer.transform(features)).astype(np.float32)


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
        for xb, fb, _ in loader:
            logits = model(xb.to(device), fb.to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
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


def train_model(name, model, x, features, y, chunk_rows, train_idx, val_idx, test_idx, output_dir, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = class_weights(y, train_idx, device)
    train_ds = ChunkDataset(x, features, y, train_idx, augment=args.augment)
    sampler = WeightedRandomSampler(sampler_weights(y, train_idx), num_samples=len(train_idx), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True)
    val_loader = DataLoader(ChunkDataset(x, features, y, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(ChunkDataset(x, features, y, test_idx), batch_size=args.batch_size)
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
        val_probs = predict_probs(model, val_loader, device)
        val_metrics = evaluate_multihead(y[val_idx], val_probs.argmax(axis=-1))
        val_f1 = val_metrics["overall_macro_f1_mean"]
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
    chunk_metrics = evaluate_multihead(y[test_idx], test_probs.argmax(axis=-1))
    session_metrics = aggregate_session_metrics(chunk_rows, test_idx, y, test_probs)
    return {
        "model": name,
        "loss": args.loss,
        "best_validation_macro_f1_mean": best_val,
        "epochs_ran": len(history),
        "chunk_level": chunk_metrics,
        "session_level_mean_chunk_probability": session_metrics,
        "checkpoint": str(output_dir / f"{name}_best.pt"),
        "history": str(output_dir / f"{name}_history.json"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="sbir_final")
    parser.add_argument("--split-csv", default="artifacts/user_session_split.csv")
    parser.add_argument("--output-dir", default="artifacts/chunked_imu_2min")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-seconds", type=float, default=120.0)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["weighted_ce", "focal"], default="focal")
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    session_df = pd.read_csv(args.split_csv) if Path(args.split_csv).exists() else discover_sessions(args.data_root)
    if "split" not in session_df:
        session_df["split"] = split_users(session_df, args.seed)
    x, features, y, chunk_rows, feature_names = build_chunk_cache(
        session_df,
        output_dir / f"chunk_cache_{int(args.chunk_seconds)}sec_steps{args.steps}.npz",
        args.chunk_seconds * 1000.0,
        args.steps,
    )
    chunk_rows.to_csv(output_dir / "chunked_user_session_split.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    train_idx = np.where(chunk_rows["split"].to_numpy() == "train")[0]
    val_idx = np.where(chunk_rows["split"].to_numpy() == "val")[0]
    test_idx = np.where(chunk_rows["split"].to_numpy() == "test")[0]
    x, mean, std = normalize_sequences(x, train_idx)
    features = normalize_features(features, train_idx)
    np.savez(output_dir / "normalization_stats.npz", sequence_mean=mean, sequence_std=std)

    models = {
        "feature_mlp": FeatureWrapper(FeatureMLP(features.shape[1])),
        "hybrid_cnn_feature": FeatureWrapper(
            FullResolutionChunkCNN(features.shape[1]) if args.steps >= 4000 else HybridCNNFeature(features.shape[1])
        ),
    }
    results = []
    for name, model in models.items():
        print(f"training {name}", flush=True)
        result = train_model(name, model, x, features, y, chunk_rows, train_idx, val_idx, test_idx, output_dir, args)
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
        "description": "2-minute IMU chunks with labels inherited from the parent session.",
        "chunk_seconds": args.chunk_seconds,
        "input_shape": {
            "chunk_sequence": [6, args.steps],
            "feature_vector_per_chunk": int(features.shape[1]),
            "sequence_channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"],
        },
        "label_mapping": {"low": "scores 0-3", "medium": "score 4", "high": "score 5"},
        "class_names": CLASS_NAMES,
        "feature_names": feature_names,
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
            "feature_normalization": "median imputation plus train-only standard scaling",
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
    with open(output_dir / "chunked_imu_2min_evaluation_results.json", "w") as f:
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
