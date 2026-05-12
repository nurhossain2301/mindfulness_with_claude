"""
Ensemble of two 100Hz hierarchical IMU checkpoints.

Baseline (win_dim=128):  equanimity=0.6751, clarity=0.5629, overall=0.6017
Config B (win_dim=256):  equanimity=0.6278, clarity=0.6312, overall=0.6074

Two ensemble strategies evaluated:
  soft_avg     — average logits from both models for every skill
  skill_select — use the stronger checkpoint per skill
                 (baseline for equanimity, Config B for concentration+clarity)

Usage:
    python run_imu_ensemble.py
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from imu_encoder.model_100hz   import HierarchicalIMU
from imu_encoder.dataset_100hz import IMU100HzDataset, load_100hz_data
from imu_encoder.dataset       import SKILLS

NPZ_100HZ  = "artifacts/imu_session_100hz.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
OUTPUT_DIR = "artifacts/imu_ensemble"
LABEL_NAMES = ["low", "medium", "high"]

CHECKPOINTS = {
    "baseline": ("artifacts/imu_encoder_100hz/best_model.pt", dict(win_dim=128, dropout=0.3)),
    "hpB":      ("artifacts/imu_100hz_hpB/best_model.pt",    dict(win_dim=256, dropout=0.4)),
}


def load_model(ckpt_path, model_kwargs, device):
    model = HierarchicalIMU(**model_kwargs).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def collect_probs(model, loader, device):
    """Returns {skill: (N, 3) softmax probs} and {skill: [true labels]}."""
    all_probs = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}
    for batch in loader:
        x_raw = batch["x_raw"].to(device)
        pre   = batch["pre"].to(device)
        mask  = batch["mask"].to(device)
        logits = model(x_raw, pre, mask)
        for s in SKILLS:
            all_probs[s].append(F.softmax(logits[s], dim=-1).cpu().numpy())
            all_true[s].extend(batch["labels"][s])
    return {s: np.concatenate(all_probs[s]) for s in SKILLS}, all_true


def compute_metrics(preds, trues):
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


def print_metrics(metrics, tag=""):
    bar = "=" * 54
    print(f"\n{bar}")
    if tag: print(f"  {tag}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(bar)
    for s in SKILLS:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
    print(bar)


def evaluate_ensemble(probs_a, probs_b, trues, strategy):
    """
    strategy:
      soft_avg     — average class probabilities across both models for all skills
      skill_select — baseline for equanimity, hpB for concentration+clarity
    """
    final_probs = {}
    if strategy == "soft_avg":
        for s in SKILLS:
            final_probs[s] = (probs_a[s] + probs_b[s]) / 2
    elif strategy == "skill_select":
        # baseline is stronger on equanimity, hpB on concentration+clarity
        final_probs["concentration"] = probs_b["concentration"]
        final_probs["clarity"]       = probs_b["clarity"]
        final_probs["equanimity"]    = probs_a["equanimity"]

    preds = {s: final_probs[s].argmax(axis=1) for s in SKILLS}
    return compute_metrics(preds, trues)


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)
    models = {name: load_model(ckpt, kw, device)
              for name, (ckpt, kw) in CHECKPOINTS.items()}
    print("Loaded checkpoints:", list(models.keys()))

    all_results = {}

    for split in ["val", "test"]:
        ds     = IMU100HzDataset(x, pre, df, split)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

        probs = {}
        trues = None
        for name, model in models.items():
            p, t = collect_probs(model, loader, device)
            probs[name] = p
            trues = t  # same ground truth for all models

        split_results = {}

        # Individual model results (reference)
        for name in models:
            preds   = {s: probs[name][s].argmax(axis=1) for s in SKILLS}
            metrics = compute_metrics(preds, trues)
            print_metrics(metrics, tag=f"{split.upper()} — {name}")
            split_results[name] = metrics

        # Ensemble strategies
        for strategy in ["soft_avg", "skill_select"]:
            metrics = evaluate_ensemble(probs["baseline"], probs["hpB"], trues, strategy)
            tag = f"{split.upper()} — ensemble:{strategy}"
            print_metrics(metrics, tag=tag)
            split_results[f"ensemble_{strategy}"] = metrics

        all_results[split] = split_results

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    with open(f"{OUTPUT_DIR}/results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary delta table
    print("\n--- TEST delta vs baseline ---")
    base = all_results["test"]["baseline"]
    for key, m in all_results["test"].items():
        if key == "baseline":
            continue
        d_ov   = m["overall_macro_f1"]          - base["overall_macro_f1"]
        d_conc = m["concentration"]["macro_f1"] - base["concentration"]["macro_f1"]
        d_clar = m["clarity"]["macro_f1"]       - base["clarity"]["macro_f1"]
        d_equa = m["equanimity"]["macro_f1"]     - base["equanimity"]["macro_f1"]
        print(f"  {key:25s}  overall={d_ov:+.4f}  "
              f"conc={d_conc:+.4f}  clarity={d_clar:+.4f}  equan={d_equa:+.4f}")
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
