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
from run_alternative_deep_models import TCNClassifier, BiGRUAttentionClassifier, TransformerClassifier
from run_deep_trick_models import FeatureMLP, HybridCNNFeature


SKILL_COLUMNS = {
    "concentration": "concentration_label",
    "clarity": "clarity_label",
    "equanimity": "equanimity_label",
}


class SingleSkillDataset(Dataset):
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


class SequenceOnlyWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x, features=None):
        logits = self.base_model(x)
        return logits[:, 0, :]


class FeatureWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x, features):
        logits = self.base_model(x, features)
        return logits[:, 0, :]


def normalize_sequences(x, train_idx):
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x[train_idx].std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def normalize_features(features, train_idx):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_features = imputer.fit_transform(features[train_idx])
    scaler.fit(train_features)
    return scaler.transform(imputer.transform(features)).astype(np.float32)


def class_weight(y, train_idx, device):
    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    counts[counts == 0] = 1.0
    return torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device)


def sampler_weight(y, train_idx):
    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    counts[counts == 0] = 1.0
    inv = counts.sum() / counts
    return torch.tensor([float(inv[y[idx]]) for idx in train_idx], dtype=torch.double)


def loss_value(logits, y, weights, loss_name):
    ce = nn.functional.cross_entropy(
        logits,
        y,
        weight=weights,
        reduction="none",
        label_smoothing=0.03,
    )
    if loss_name == "focal":
        pt = torch.exp(-ce)
        ce = ((1.0 - pt) ** 2.0) * ce
    return ce.mean()


def predict(model, loader, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, fb, _ in loader:
            preds.append(model(xb.to(device), fb.to(device)).argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds)


def metrics_for_skill(y_true, y_pred):
    packed_true = np.zeros((len(y_true), 3), dtype=np.int64)
    packed_pred = np.zeros((len(y_pred), 3), dtype=np.int64)
    packed_true[:, 0] = y_true
    packed_pred[:, 0] = y_pred
    return evaluate_predictions(packed_true, packed_pred)["concentration"]


def train_model(name, model, x, features, y, train_idx, val_idx, test_idx, output_dir, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = class_weight(y, train_idx, device)
    train_ds = SingleSkillDataset(x, features, y, train_idx, augment=args.augment)
    if args.weighted_sampler:
        sampler = WeightedRandomSampler(sampler_weight(y, train_idx), num_samples=len(train_idx), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SingleSkillDataset(x, features, y, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(SingleSkillDataset(x, features, y, test_idx), batch_size=args.batch_size)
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
        val_metric = metrics_for_skill(y[val_idx], val_pred)
        val_f1 = val_metric["macro_f1"]
        scheduler.step(val_f1)
        history.append({"epoch": epoch, "train_loss": total / len(train_idx), "validation_macro_f1": val_f1})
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
    test_pred = predict(model, test_loader, device)
    metric = metrics_for_skill(y[test_idx], test_pred)
    torch.save(model.state_dict(), output_dir / f"{name}_best.pt")
    with open(output_dir / f"{name}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    return {
        "model": name,
        "loss": args.loss,
        "macro_f1": metric["macro_f1"],
        "accuracy": metric["accuracy"],
        "confusion_matrix": metric["confusion_matrix"],
        "best_validation_macro_f1": best_val,
        "epochs_ran": len(history),
        "checkpoint": str(output_dir / f"{name}_best.pt"),
        "history": str(output_dir / f"{name}_history.json"),
    }


def make_models(n_features):
    return {
        "tcn": SequenceOnlyWrapper(TCNClassifier(heads=1)),
        "bigru_attention": SequenceOnlyWrapper(BiGRUAttentionClassifier(heads=1)),
        "transformer_encoder": SequenceOnlyWrapper(TransformerClassifier(heads=1)),
        "feature_mlp": FeatureWrapper(FeatureMLP(n_features, heads=1)),
        "hybrid_cnn_feature": FeatureWrapper(HybridCNNFeature(n_features, heads=1)),
    }


def load_split_dataframe(args):
    if Path(args.split_csv).exists():
        return pd.read_csv(args.split_csv)
    df = discover_sessions(args.data_root)
    df["split"] = split_users(df, args.seed)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="sbir_final")
    parser.add_argument("--split-csv", default="artifacts/user_session_split.csv")
    parser.add_argument("--source-output-dir", default="artifacts")
    parser.add_argument("--output-dir", default="artifacts/single_skill_deep_models")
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
    parser.add_argument("--weighted-sampler", action="store_true", default=True)
    parser.add_argument("--no-weighted-sampler", dest="weighted_sampler", action="store_false")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_split_dataframe(args)
    x, features, feature_names = build_cache(df, Path(args.source_output_dir) / f"sensor_cache_steps{args.steps}.npz", args.steps)
    train_idx = np.where(df["split"].to_numpy() == "train")[0]
    val_idx = np.where(df["split"].to_numpy() == "val")[0]
    test_idx = np.where(df["split"].to_numpy() == "test")[0]
    x, mean, std = normalize_sequences(x, train_idx)
    features = normalize_features(features, train_idx)
    np.savez(output_dir / "normalization_stats.npz", sequence_mean=mean, sequence_std=std)

    all_results = {}
    for skill, col in SKILL_COLUMNS.items():
        print(f"skill {skill}", flush=True)
        skill_dir = output_dir / skill
        skill_dir.mkdir(parents=True, exist_ok=True)
        y = df[col].to_numpy(dtype=np.int64)
        skill_results = []
        for name, model in make_models(features.shape[1]).items():
            print(f"training {skill}/{name}", flush=True)
            result = train_model(name, model, x, features, y, train_idx, val_idx, test_idx, skill_dir, args)
            skill_results.append(result)
            print(json.dumps({"skill": skill, "model": name, "macro_f1": result["macro_f1"]}), flush=True)
        best = max(skill_results, key=lambda item: item["macro_f1"])
        all_results[skill] = {
            "best_model": best["model"],
            "best_macro_f1": best["macro_f1"],
            "results": skill_results,
        }

    summary = {
        "description": "Single-skill 3-class deep classifiers trained separately for concentration, clarity, and equanimity.",
        "input_shape": {
            "sequence_per_session": [6, args.steps],
            "feature_vector_per_session": int(features.shape[1]),
            "sequence_channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"],
        },
        "feature_names": feature_names,
        "training_tricks": {
            "loss": args.loss,
            "class_weights": "inverse-frequency class weights for the current skill",
            "weighted_sampler": args.weighted_sampler,
            "sequence_normalization": "train-only channel z-score",
            "feature_normalization": "median imputation plus train-only standard scaling",
            "augmentation": args.augment,
            "label_smoothing": 0.03,
            "gradient_clipping": 3.0,
            "early_stopping": f"patience={args.patience} on validation macro-F1",
        },
        "splits": {
            split: {
                "sessions": int((df["split"] == split).sum()),
                "users": int(df.loc[df["split"] == split, "user_id"].nunique()),
            }
            for split in ["train", "val", "test"]
        },
        "skills": all_results,
    }
    with open(output_dir / "single_skill_deep_evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({skill: data["best_macro_f1"] for skill, data in all_results.items()}, indent=2))


if __name__ == "__main__":
    main()
