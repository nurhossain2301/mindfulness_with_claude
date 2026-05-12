"""
Composite-only ensemble eval over multiple multi-scale checkpoints.

Usage:
    python run_composite_ensemble_eval.py \
        --ckpts artifacts/composite_baseline_seed42/best_model.pt \
                artifacts/composite_baseline_seed123/best_model.pt \
                artifacts/composite_baseline_seed7/best_model.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from imu_encoder.model_multiscale import MultiScaleHierarchicalIMU
from imu_encoder.dataset_100hz   import IMU100HzDataset, load_100hz_data

NPZ_100HZ = "artifacts/imu_session_100hz.npz"
CSV_PATH  = "artifacts/user_session_split.csv"
SKILL     = "composite"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--output_dir", type=str, default="artifacts/composite_ensemble")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    probs, trues = [], []
    for batch in loader:
        logits = model(batch["x_raw"].to(device), batch["pre"].to(device),
                       batch["mask"].to(device))
        probs.append(F.softmax(logits[SKILL], dim=-1).cpu().numpy())
        trues.extend(batch["labels"][SKILL])
    return np.concatenate(probs, 0), trues


def metrics_for(preds, trues, tag):
    f1  = f1_score(trues, preds, average="macro", zero_division=0)
    acc = accuracy_score(trues, preds)
    cm  = confusion_matrix(trues, preds, labels=[0, 1, 2]).tolist()
    print(f"  {tag:35s}  F1={f1:.4f}  Acc={acc:.4f}")
    for r, row in enumerate(cm):
        print(f"    [{['low','medium','high'][r]:6s}] {row}")
    return {"macro_f1": float(f1), "accuracy": float(acc), "confusion_matrix": cm}


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)

    results = {}
    for split in ["val", "test"]:
        print(f"\n{'='*60}\n  {split.upper()} — composite-only ensemble (N={len(args.ckpts)})\n{'='*60}")
        ds = IMU100HzDataset(x, pre, df, split, extra_skills=("composite",))
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

        probs_sum, trues_ref = None, None
        per_seed = []
        for i, ckpt in enumerate(args.ckpts):
            model = MultiScaleHierarchicalIMU(skills=["composite"]).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            probs, trues = collect_probs(model, loader, device)
            if probs_sum is None:
                probs_sum, trues_ref = probs.copy(), trues
            else:
                probs_sum = probs_sum + probs
            solo = metrics_for(probs.argmax(-1).tolist(), trues, f"[seed {i}] {Path(ckpt).parent.name}")
            per_seed.append((ckpt, solo))

        avg = probs_sum / len(args.ckpts)
        ens = metrics_for(avg.argmax(-1).tolist(), trues_ref,
                          f"ENSEMBLE (soft-avg, N={len(args.ckpts)})")
        results[split] = {"ensemble": ens,
                          "per_seed": [(c, m["macro_f1"]) for c, m in per_seed]}
        with open(f"{args.output_dir}/{split}_metrics.json", "w") as f:
            json.dump(ens, f, indent=2)

    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n--- Summary (test composite F1) ---")
    for c, f1 in results["test"]["per_seed"]:
        print(f"  {Path(c).parent.name:45s}  {f1:.4f}")
    print(f"  ENSEMBLE (3-seed soft-avg):                    {results['test']['ensemble']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
