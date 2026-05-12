"""
3-seed SSL-LP ensemble: combine seeds 42, 123, 7 of the SSL-initialised linear-probe
multi-scale encoder. Evaluates four combiners on val + test:

  * single best (val):        report the single seed with highest val overall F1
  * soft_avg:                 average softmax probs across 3 seeds
  * val_skill_select:         per skill, pick the seed with highest val F1 for that skill
                              (this is the only realistic combiner; the rule is decided
                              entirely on val, no test info used)
  * oracle_skill_select:      per skill, pick the seed with highest test F1 (upper bound)

Background:
  Exp 25 ran the same combiner suite on 3 *from-scratch* multi-scale seeds. There the
  val_skill_select underperformed the single best seed because the val set (102 sessions,
  7 high-equan) was too small to reliably identify which seed deserved which skill. With
  SSL-initialised encoders the per-seed variance should be lower and val signal cleaner.

Usage:
  python run_ssl_lp_seed_ensemble.py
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

DEFAULT_SEED_DIRS = {
    42:  "artifacts/imu_multiscale_ssl_lp",
    123: "artifacts/imu_multiscale_ssl_lp_seed123",
    7:   "artifacts/imu_multiscale_ssl_lp_seed7",
}


def build_model(device):
    return MultiScaleHierarchicalIMU(
        small_dim=128, mid_dim=128, large_dim=256,
        fusion_dim=256, dropout=0.4,
    ).to(device)


@torch.no_grad()
def collect_probs(model, loader, device):
    """Returns {skill: (N, 3) softmax probs}, {skill: [int true]}."""
    probs = {s: [] for s in SKILLS}
    trues = {s: [] for s in SKILLS}
    model.eval()
    for batch in loader:
        x   = batch["x_raw"].to(device)
        pre = batch["pre"].to(device)
        msk = batch["mask"].to(device)
        logits = model(x, pre, msk)
        for s in SKILLS:
            probs[s].append(F.softmax(logits[s], dim=-1).cpu().numpy())
            trues[s].extend(batch["labels"][s])
    return {s: np.concatenate(probs[s]) for s in SKILLS}, trues


def per_skill_f1(probs: dict, trues: dict) -> dict:
    out = {}
    for s in SKILLS:
        pred = probs[s].argmax(axis=-1)
        out[s] = f1_score(trues[s], pred, average="macro", zero_division=0)
    out["overall"] = float(np.mean([out[s] for s in SKILLS]))
    return out


def metrics_from_pred(pred: dict, trues: dict) -> dict:
    out = {}
    for s in SKILLS:
        f1 = f1_score(trues[s], pred[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], pred[s])
        cm  = confusion_matrix(trues[s], pred[s], labels=[0, 1, 2])
        out[s] = {"macro_f1": float(f1), "accuracy": float(acc),
                  "confusion_matrix": cm.tolist()}
    out["overall_macro_f1"] = float(np.mean([out[s]["macro_f1"] for s in SKILLS]))
    return out


def print_block(tag: str, m: dict):
    bar = "=" * 60
    print(f"\n{bar}\n  {tag}\n  Overall macro F1: {m['overall_macro_f1']:.4f}\n{bar}")
    for s in SKILLS:
        print(f"  {s:15s}  F1={m[s]['macro_f1']:.4f}  Acc={m[s]['accuracy']:.4f}")
    print(bar)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed_dirs", type=str, nargs="+", default=None,
                   help="Override default seed dirs (seed:dir pairs, e.g. 42:foo 123:bar)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output", type=str, default="artifacts/ssl_lp_seed_ensemble.json")
    args = p.parse_args()

    seed_dirs = DEFAULT_SEED_DIRS
    if args.seed_dirs:
        seed_dirs = {}
        for kv in args.seed_dirs:
            k, v = kv.split(":")
            seed_dirs[int(k)] = v
    print(f"Combining seeds: {list(seed_dirs.keys())}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH)

    val_ds  = IMU100HzDataset(x, pre, df, "val")
    test_ds = IMU100HzDataset(x, pre, df, "test")
    val_loader  = DataLoader(val_ds,  batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    seed_probs_val, seed_probs_test = {}, {}
    val_trues, test_trues = None, None
    per_seed_f1 = {}

    for seed, sdir in seed_dirs.items():
        ckpt = Path(sdir) / "best_model.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        model = build_model(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))

        v_probs, v_trues = collect_probs(model, val_loader,  device)
        t_probs, t_trues = collect_probs(model, test_loader, device)
        val_trues  = v_trues   if val_trues  is None else val_trues
        test_trues = t_trues   if test_trues is None else test_trues
        seed_probs_val[seed]  = v_probs
        seed_probs_test[seed] = t_probs

        f1_v = per_skill_f1(v_probs, val_trues)
        f1_t = per_skill_f1(t_probs, test_trues)
        per_seed_f1[seed] = {"val": f1_v, "test": f1_t}
        print(f"\n--- seed {seed} ({sdir}) ---")
        print(f"  val:  overall={f1_v['overall']:.4f}  conc={f1_v['concentration']:.4f}  clar={f1_v['clarity']:.4f}  equan={f1_v['equanimity']:.4f}")
        print(f"  test: overall={f1_t['overall']:.4f}  conc={f1_t['concentration']:.4f}  clar={f1_t['clarity']:.4f}  equan={f1_t['equanimity']:.4f}")

    # ── 1. Single best by val overall ──────────────────────────────────────────
    best_seed = max(seed_dirs.keys(),
                    key=lambda s: per_seed_f1[s]["val"]["overall"])
    best_pred = {s: seed_probs_test[best_seed][s].argmax(-1) for s in SKILLS}
    m_best = metrics_from_pred(best_pred, test_trues)
    print_block(f"Single best seed by VAL overall (seed {best_seed})", m_best)

    # ── 2. soft_avg ────────────────────────────────────────────────────────────
    avg_pred = {}
    for s in SKILLS:
        avg = np.mean([seed_probs_test[k][s] for k in seed_dirs], axis=0)
        avg_pred[s] = avg.argmax(-1)
    m_avg = metrics_from_pred(avg_pred, test_trues)
    print_block("soft_avg (3-seed average softmax)", m_avg)

    # ── 3. val_skill_select ────────────────────────────────────────────────────
    val_pick = {s: max(seed_dirs.keys(),
                       key=lambda k: per_seed_f1[k]["val"][s]) for s in SKILLS}
    val_sel_pred = {s: seed_probs_test[val_pick[s]][s].argmax(-1) for s in SKILLS}
    m_val = metrics_from_pred(val_sel_pred, test_trues)
    print_block(f"val_skill_select  (picks {val_pick})", m_val)

    # ── 4. oracle skill_select (upper bound) ───────────────────────────────────
    test_pick = {s: max(seed_dirs.keys(),
                        key=lambda k: per_seed_f1[k]["test"][s]) for s in SKILLS}
    oracle_pred = {s: seed_probs_test[test_pick[s]][s].argmax(-1) for s in SKILLS}
    m_oracle = metrics_from_pred(oracle_pred, test_trues)
    print_block(f"oracle skill_select  (picks {test_pick})", m_oracle)

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY (test overall F1)")
    print("=" * 60)
    print(f"  Single best (val):           {m_best['overall_macro_f1']:.4f}")
    print(f"  soft_avg:                    {m_avg['overall_macro_f1']:.4f}")
    print(f"  val_skill_select:            {m_val['overall_macro_f1']:.4f}")
    print(f"  oracle_skill_select (UB):    {m_oracle['overall_macro_f1']:.4f}")
    print("=" * 60)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_blob = {
        "per_seed":       per_seed_f1,
        "single_best":    {"seed": best_seed, "metrics": m_best},
        "soft_avg":       m_avg,
        "val_skill_select":   {"picks": val_pick,  "metrics": m_val},
        "oracle_skill_select": {"picks": test_pick, "metrics": m_oracle},
    }
    with open(args.output, "w") as f:
        json.dump(out_blob, f, indent=2)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
