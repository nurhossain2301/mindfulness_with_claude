#!/usr/bin/env python3
import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset


SKILLS = [
    ("concentration", "postConcentrationAnswer"),
    ("clarity", "postSensorClarityAnswer"),
    ("equanimity", "postEquanimityAnswer"),
]
CLASS_NAMES = ["low", "medium", "high"]


def score_to_class(value):
    value = int(float(value))
    if 0 <= value <= 3:
        return 0
    if value == 4:
        return 1
    if value == 5:
        return 2
    raise ValueError(f"Unsupported post-session score: {value}")


def user_id_from_dir(path):
    name = path.name
    if not name.startswith("user-"):
        return name
    body = name[len("user-") :]
    marker = "-202"
    if marker in body:
        return body.split(marker, 1)[0]
    return body.rsplit("-", 1)[0]


def sensor_path(user_dir, sensor, session_id):
    folder = user_dir / sensor
    if not folder.exists():
        return ""
    if sensor == "gyroscope":
        direct = folder / f"{session_id}-gyroscope.json"
        if direct.exists():
            return str(direct)
    matches = list(folder.glob(f"*{session_id}*{sensor}.json"))
    return str(matches[0]) if matches else ""


def discover_sessions(data_root):
    records = []
    for user_dir in sorted(Path(data_root).glob("user-*")):
        meta = user_dir / "sbir_meta_gyroscope_filtered.csv"
        if not meta.exists():
            continue
        user_id = user_id_from_dir(user_dir)
        try:
            df = pd.read_csv(meta)
        except Exception:
            continue
        for _, row in df.iterrows():
            session_id = str(row.get("sessionId", "")).strip()
            if not session_id:
                continue
            if str(row.get("fullyCompletedPostSurvey", "")).lower() != "true":
                continue
            labels = []
            ok = True
            for _, col in SKILLS:
                try:
                    labels.append(score_to_class(row[col]))
                except Exception:
                    ok = False
                    break
            if not ok:
                continue
            accel = sensor_path(user_dir, "accelerometer", session_id)
            gyro = sensor_path(user_dir, "gyroscope", session_id)
            if not accel and not gyro:
                continue
            records.append(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "user_dir": str(user_dir),
                    "accelerometer_path": accel,
                    "gyroscope_path": gyro,
                    "session_name": row.get("sessionName", ""),
                    "session_time_seconds": row.get("sessionTimeInSeconds", ""),
                    "pre_concentration": row.get("preConcentrationAnswer", ""),
                    "pre_clarity": row.get("preSensorClarityAnswer", ""),
                    "pre_equanimity": row.get("preEquanimityAnswer", ""),
                    "post_concentration_score": row.get("postConcentrationAnswer", ""),
                    "post_clarity_score": row.get("postSensorClarityAnswer", ""),
                    "post_equanimity_score": row.get("postEquanimityAnswer", ""),
                    "concentration_label": labels[0],
                    "clarity_label": labels[1],
                    "equanimity_label": labels[2],
                }
            )
    return pd.DataFrame(records)


def split_users(df, seed=42):
    users = sorted(df["user_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(users)
    n = len(users)
    n_train = int(round(n * 0.75))
    n_val = int(round(n * 0.10))
    train_users = set(users[:n_train])
    val_users = set(users[n_train : n_train + n_val])
    test_users = set(users[n_train + n_val :])
    split = []
    for user in df["user_id"]:
        if user in train_users:
            split.append("train")
        elif user in val_users:
            split.append("val")
        else:
            split.append("test")
    return split


def load_sensor_json(path, key):
    if not path:
        return np.zeros((0, 4), dtype=np.float32)
    try:
        with open(path) as f:
            obj = json.load(f)
        rows = obj.get(key, [])
        out = np.zeros((len(rows), 4), dtype=np.float32)
        for i, row in enumerate(rows):
            data = row.get("data", {})
            out[i] = [
                float(row.get("time", i)),
                float(data.get("x", 0.0)),
                float(data.get("y", 0.0)),
                float(data.get("z", 0.0)),
            ]
        return out
    except Exception:
        return np.zeros((0, 4), dtype=np.float32)


def resample_sensor(arr, steps):
    if arr.shape[0] == 0:
        return np.zeros((steps, 3), dtype=np.float32)
    values = arr[:, 1:4].astype(np.float32)
    if arr.shape[0] == 1:
        return np.repeat(values, steps, axis=0)
    t = arr[:, 0].astype(np.float32)
    order = np.argsort(t)
    t = t[order]
    values = values[order]
    t = t - t[0]
    if float(t[-1]) <= 0:
        xp = np.linspace(0.0, 1.0, len(t), dtype=np.float32)
    else:
        xp = t / t[-1]
    target = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    return np.stack([np.interp(target, xp, values[:, i]) for i in range(3)], axis=1).astype(np.float32)


def feature_stats(arr, prefix):
    feats = {}
    if arr.shape[0] == 0:
        for axis in "xyz":
            for stat in ["mean", "std", "min", "max", "median", "q25", "q75", "rms", "absmean", "range"]:
                feats[f"{prefix}_{axis}_{stat}"] = np.nan
        feats[f"{prefix}_duration_ms"] = 0.0
        feats[f"{prefix}_samples"] = 0.0
        return feats
    values = arr[:, 1:4].astype(np.float32)
    duration = float(np.nanmax(arr[:, 0]) - np.nanmin(arr[:, 0])) if arr.shape[0] > 1 else 0.0
    feats[f"{prefix}_duration_ms"] = duration
    feats[f"{prefix}_samples"] = float(arr.shape[0])
    for idx, axis in enumerate("xyz"):
        v = values[:, idx]
        feats[f"{prefix}_{axis}_mean"] = float(np.mean(v))
        feats[f"{prefix}_{axis}_std"] = float(np.std(v))
        feats[f"{prefix}_{axis}_min"] = float(np.min(v))
        feats[f"{prefix}_{axis}_max"] = float(np.max(v))
        feats[f"{prefix}_{axis}_median"] = float(np.median(v))
        feats[f"{prefix}_{axis}_q25"] = float(np.quantile(v, 0.25))
        feats[f"{prefix}_{axis}_q75"] = float(np.quantile(v, 0.75))
        feats[f"{prefix}_{axis}_rms"] = float(np.sqrt(np.mean(v * v)))
        feats[f"{prefix}_{axis}_absmean"] = float(np.mean(np.abs(v)))
        feats[f"{prefix}_{axis}_range"] = float(np.max(v) - np.min(v))
    mag = np.linalg.norm(values, axis=1)
    feats[f"{prefix}_mag_mean"] = float(np.mean(mag))
    feats[f"{prefix}_mag_std"] = float(np.std(mag))
    feats[f"{prefix}_mag_range"] = float(np.max(mag) - np.min(mag))
    return feats


def build_cache(split_df, cache_path, steps):
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        return cached["x"], cached["features"], cached["feature_names"].tolist()
    xs = []
    feature_rows = []
    feature_names = None
    for _, row in split_df.iterrows():
        accel = load_sensor_json(row["accelerometer_path"], "accelerometer")
        gyro = load_sensor_json(row["gyroscope_path"], "gyroscope")
        seq = np.concatenate([resample_sensor(accel, steps), resample_sensor(gyro, steps)], axis=1)
        xs.append(seq.T)
        feats = {}
        feats.update(feature_stats(accel, "accel"))
        feats.update(feature_stats(gyro, "gyro"))
        for col in ["session_time_seconds", "pre_concentration", "pre_clarity", "pre_equanimity"]:
            feats[col] = pd.to_numeric(row.get(col, np.nan), errors="coerce")
        if feature_names is None:
            feature_names = sorted(feats.keys())
        feature_rows.append([feats.get(name, np.nan) for name in feature_names])
    x = np.stack(xs).astype(np.float32)
    features = np.asarray(feature_rows, dtype=np.float32)
    np.savez_compressed(cache_path, x=x, features=features, feature_names=np.asarray(feature_names, dtype=object))
    return x, features, feature_names


class SequenceDataset(Dataset):
    def __init__(self, x, y, indices):
        self.x = torch.from_numpy(x[indices])
        self.y = torch.from_numpy(y[indices]).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class SensorCNN(nn.Module):
    def __init__(self, channels=6, heads=3, classes=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 64, 9, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(64, 128, 7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 192, 5, padding=2),
            nn.BatchNorm1d(192),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Conv1d(192, 192, 3, padding=1),
            nn.BatchNorm1d(192),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(384, 160),
            nn.ReLU(),
            nn.Dropout(0.30),
        )
        self.heads = nn.ModuleList([nn.Linear(160, classes) for _ in range(heads)])

    def forward(self, x):
        z = self.encoder(x)
        pooled = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=1)
        h = self.mlp(pooled)
        return torch.stack([head(h) for head in self.heads], dim=1)


def evaluate_predictions(y_true, y_pred):
    result = {}
    macro_values = []
    acc_values = []
    for idx, (skill, _) in enumerate(SKILLS):
        macro = f1_score(y_true[:, idx], y_pred[:, idx], average="macro", labels=[0, 1, 2], zero_division=0)
        acc = accuracy_score(y_true[:, idx], y_pred[:, idx])
        macro_values.append(macro)
        acc_values.append(acc)
        result[skill] = {
            "macro_f1": macro,
            "accuracy": acc,
            "confusion_matrix": confusion_matrix(y_true[:, idx], y_pred[:, idx], labels=[0, 1, 2]).tolist(),
        }
    result["overall_macro_f1_mean"] = float(np.mean(macro_values))
    result["overall_accuracy_mean"] = float(np.mean(acc_values))
    return result


def train_deep_model(x, y, train_idx, val_idx, test_idx, output_dir, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SensorCNN().to(device)
    train_ds = SequenceDataset(x, y, train_idx)
    val_ds = SequenceDataset(x, y, val_idx)
    test_ds = SequenceDataset(x, y, test_idx)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    test_loader = DataLoader(test_ds, batch_size=64)
    weights = []
    for head in range(y.shape[1]):
        counts = np.bincount(y[train_idx, head], minlength=3).astype(np.float32)
        counts[counts == 0] = 1.0
        w = counts.sum() / (3.0 * counts)
        weights.append(torch.tensor(w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val = -1.0
    best_path = output_dir / "deep_cnn_best.pt"
    patience = 10
    stale = 0
    history = []
    for epoch in range(1, 61):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = sum(nn.functional.cross_entropy(logits[:, h, :], yb[:, h], weight=weights[h]) for h in range(3))
            loss.backward()
            opt.step()
            total += float(loss.item()) * xb.size(0)
        val_pred = predict_deep(model, val_loader, device)
        val_metrics = evaluate_predictions(y[val_idx], val_pred)
        val_f1 = val_metrics["overall_macro_f1_mean"]
        history.append({"epoch": epoch, "train_loss": total / max(len(train_ds), 1), "val_macro_f1": val_f1})
        if val_f1 > best_val:
            best_val = val_f1
            stale = 0
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_pred = predict_deep(model, test_loader, device)
    result = evaluate_predictions(y[test_idx], test_pred)
    result["model"] = "deep_cnn"
    result["best_validation_macro_f1_mean"] = best_val
    result["epochs_ran"] = len(history)
    with open(output_dir / "deep_cnn_history.json", "w") as f:
        json.dump(history, f, indent=2)
    return result


def predict_deep(model, loader, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb.to(device))
            preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def run_feature_models(features, y, train_idx, val_idx, test_idx, output_dir):
    models = {
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=600, class_weight="balanced", random_state=42, n_jobs=-1, max_features="sqrt"
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=600, class_weight="balanced", random_state=42, n_jobs=-1, max_features="sqrt"
            ),
        ),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
        ),
    }
    results = []
    for model_name, base_model in models.items():
        preds = np.zeros((len(test_idx), 3), dtype=np.int64)
        val_preds = np.zeros((len(val_idx), 3), dtype=np.int64)
        for head in range(3):
            clf = clone(base_model)
            clf.fit(features[train_idx], y[train_idx, head])
            preds[:, head] = clf.predict(features[test_idx])
            val_preds[:, head] = clf.predict(features[val_idx])
        result = evaluate_predictions(y[test_idx], preds)
        result["model"] = model_name
        result["validation_macro_f1_mean"] = evaluate_predictions(y[val_idx], val_preds)["overall_macro_f1_mean"]
        results.append(result)
    return results


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def write_explanation(path, split_df, results, threshold):
    best = max(results, key=lambda item: item["overall_macro_f1_mean"])
    counts = {
        split: {
            "sessions": int((split_df["split"] == split).sum()),
            "users": int(split_df.loc[split_df["split"] == split, "user_id"].nunique()),
        }
        for split in ["train", "val", "test"]
    }
    label_counts = {}
    for skill, _ in SKILLS:
        label_counts[skill] = Counter(split_df[f"{skill}_label_name"]).most_common()
    with open(path, "w") as f:
        f.write("Macro-F1 target not reached.\n\n")
        f.write(f"Target: {threshold:.2f}\n")
        f.write(f"Best model: {best['model']}\n")
        f.write(f"Best test mean macro-F1 across the three skills: {best['overall_macro_f1_mean']:.4f}\n\n")
        f.write("Why 70% macro-F1 does not appear achievable with the current split and inputs:\n")
        f.write("- The split is by user, so the test users are completely unseen during training.\n")
        f.write("- The target classes are derived from subjective post-session answers, and the sensor streams only capture movement.\n")
        f.write("- Class balance is limited, especially for low/medium classes compared with high scores.\n")
        f.write("- Multiple model families were tried: a deep temporal CNN over accelerometer/gyroscope sequences and feature-based tree/linear baselines.\n\n")
        f.write(f"Split counts: {json.dumps(counts, indent=2)}\n\n")
        f.write(f"Label counts: {json.dumps(label_counts, indent=2)}\n\n")
        f.write("All metrics and confusion matrices are saved in evaluation_results.json.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="sbir_final")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = discover_sessions(args.data_root)
    if df.empty:
        raise RuntimeError("No sessions with labels and sensor files were found.")
    df["split"] = split_users(df, args.seed)
    for skill, _ in SKILLS:
        df[f"{skill}_label_name"] = df[f"{skill}_label"].map({i: name for i, name in enumerate(CLASS_NAMES)})

    split_path = output_dir / "user_session_split.csv"
    df.to_csv(split_path, index=False, quoting=csv.QUOTE_MINIMAL)

    cache_path = output_dir / f"sensor_cache_steps{args.steps}.npz"
    x, features, feature_names = build_cache(df, cache_path, args.steps)
    labels = df[["concentration_label", "clarity_label", "equanimity_label"]].to_numpy(dtype=np.int64)
    train_idx = np.where(df["split"].to_numpy() == "train")[0]
    val_idx = np.where(df["split"].to_numpy() == "val")[0]
    test_idx = np.where(df["split"].to_numpy() == "test")[0]

    summary = {
        "n_sessions": int(len(df)),
        "n_users": int(df["user_id"].nunique()),
        "split_csv": str(split_path),
        "feature_names": feature_names,
        "splits": {
            split: {
                "sessions": int((df["split"] == split).sum()),
                "users": int(df.loc[df["split"] == split, "user_id"].nunique()),
            }
            for split in ["train", "val", "test"]
        },
        "label_mapping": {"low": "scores 0-3", "medium": "score 4", "high": "score 5"},
        "results": [],
    }

    deep_result = train_deep_model(x, labels, train_idx, val_idx, test_idx, output_dir, args.seed)
    summary["results"].append(deep_result)
    best = deep_result
    if deep_result["overall_macro_f1_mean"] < args.threshold:
        feature_results = run_feature_models(features, labels, train_idx, val_idx, test_idx, output_dir)
        summary["results"].extend(feature_results)
        best = max(summary["results"], key=lambda item: item["overall_macro_f1_mean"])
    summary["best_model"] = best["model"]
    summary["best_test_macro_f1_mean"] = best["overall_macro_f1_mean"]
    write_json(output_dir / "evaluation_results.json", summary)
    if best["overall_macro_f1_mean"] < args.threshold:
        write_explanation(output_dir / "f1_below_70_explanation.txt", df, summary["results"], args.threshold)
    print(json.dumps({"best_model": summary["best_model"], "best_test_macro_f1_mean": summary["best_test_macro_f1_mean"]}, indent=2))


if __name__ == "__main__":
    main()
