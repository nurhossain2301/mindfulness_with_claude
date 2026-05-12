"""
Soft-probability ensemble eval over multiple multi-scale checkpoints.

Usage:
    python run_ensemble_eval.py \
        --ckpts artifacts/imu_multiscale/best_model.pt \
                artifacts/imu_multiscale_seed123/best_model.pt \
                artifacts/imu_multiscale_seed7/best_model.pt \
        --output_dir artifacts/imu_multiscale_ensemble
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
from imu_encoder.dataset         import SKILLS

NPZ_100HZ = "artifacts/imu_session_100hz.npz"
CSV_PATH  = "artifacts/user_session_split.csv"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True,
                   help="Paths to multi-scale best_model.pt checkpoints")
    p.add_argument("--output_dir", type=str, default="artifacts/imu_multiscale_ensemble")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    probs = {s: [] for s in SKILLS}
    trues = {s: [] for s in SKILLS}
    for batch in loader:
        x_raw = batch["x_raw"].to(device)
        pre   = batch["pre"].to(device)
        mask  = batch["mask"].to(device)
        logits = model(x_raw, pre, mask)
        for s in SKILLS:
            probs[s].append(F.softmax(logits[s], dim=-1).cpu().numpy())
            trues[s].extend(batch["labels"][s])
    return {s: np.concatenate(probs[s], axis=0) for s in SKILLS}, trues


def compute_metrics(preds, trues):
    out, f1s = {}, []
    for s in SKILLS:
        f1  = f1_score(trues[s], preds[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], preds[s])
        cm  = confusion_matrix(trues[s], preds[s], labels=[0, 1, 2]).tolist()
        out[s] = {"macro_f1": float(f1), "accuracy": float(acc), "confusion_matrix": cm}
        f1s.append(f1)
    out["overall_macro_f1"] = float(np.mean(f1s))
    return out


def print_metrics(metrics, tag):
    bar = "=" * 54
    print(f"\n{bar}\n  {tag}\n  Overall macro F1: {metrics['overall_macro_f1']:.4f}\n{bar}")
    for s in SKILLS:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
        for r, row in enumerate(m["confusion_matrix"]):
            print(f"    [{['low','medium','high'][r]:6s}] {row}")
    print(bar)


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)

    results = {}
    per_seed_results = []
    for split in ["val", "test"]:
        ds = IMU100HzDataset(x, pre, df, split)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

        probs_sum = None
        trues_ref = None
        for i, ckpt in enumerate(args.ckpts):
            model = MultiScaleHierarchicalIMU().to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            probs, trues = collect_probs(model, loader, device)
            if probs_sum is None:
                probs_sum = {s: probs[s].copy() for s in SKILLS}
                trues_ref = trues
            else:
                for s in SKILLS:
                    probs_sum[s] += probs[s]

            # Per-seed metrics
            preds_solo = {s: probs[s].argmax(-1).tolist() for s in SKILLS}
            solo_m = compute_metrics(preds_solo, trues)
            if split == "test":
                per_seed_results.append((ckpt, solo_m))
                print(f"  [seed {i}] {ckpt}: test F1={solo_m['overall_macro_f1']:.4f}  "
                      f"conc={solo_m['concentration']['macro_f1']:.4f}  "
                      f"clar={solo_m['clarity']['macro_f1']:.4f}  "
                      f"equan={solo_m['equanimity']['macro_f1']:.4f}")

        probs_avg = {s: probs_sum[s] / len(args.ckpts) for s in SKILLS}
        preds_ens = {s: probs_avg[s].argmax(-1).tolist() for s in SKILLS}
        metrics = compute_metrics(preds_ens, trues_ref)
        print_metrics(metrics, f"{split.upper()} — Multi-Scale Ensemble (N={len(args.ckpts)})")
        results[split] = metrics
        with open(f"{args.output_dir}/{split}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump({"results": results,
                   "ckpts": list(args.ckpts),
                   "per_seed_test": [(c, m["overall_macro_f1"]) for c, m in per_seed_results]},
                  f, indent=2)

    t = results["test"]
    print("\n--- vs baselines (test) ---")
    print(f"  Ensemble (this run):              overall={t['overall_macro_f1']:.4f}  "
          f"conc={t['concentration']['macro_f1']:.4f}  "
          f"clarity={t['clarity']['macro_f1']:.4f}  "
          f"equan={t['equanimity']['macro_f1']:.4f}")
    print(f"  Multi-scale (seed 42 single):     overall=0.6262")
    print(f"  100Hz skill_select ensemble:      overall=0.6232")
    print(f"  Skill-specific LoRA (best LLM):   overall=0.6475")
    print(f"  Hybrid skill_select (Exp 19 #1):  overall=0.6622")


if __name__ == "__main__":
    main()
