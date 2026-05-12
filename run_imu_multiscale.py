"""
Multi-scale hierarchical 100 Hz IMU encoder — train and evaluate.

Three parallel branches (2.5 s / 5 s / 10 s windows) escape the single-scale
win_dim trade-off observed in earlier configs.

Usage:
    python run_imu_multiscale.py
    python run_imu_multiscale.py --epochs 120 --lr 5e-4 --augment
    python run_imu_multiscale.py --eval_only
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from imu_encoder.model_multiscale import MultiScaleHierarchicalIMU
from imu_encoder.dataset_100hz   import IMU100HzDataset, load_100hz_data
from imu_encoder.dataset         import SKILLS

NPZ_100HZ   = "artifacts/imu_session_100hz.npz"
CSV_PATH    = "artifacts/user_session_split.csv"
OUTPUT_DIR  = "artifacts/imu_multiscale"
LABEL_NAMES = ["low", "medium", "high"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",         type=int,   default=100)
    p.add_argument("--lr",             type=float, default=5e-4)
    p.add_argument("--batch_size",     type=int,   default=32)
    p.add_argument("--weight_decay",   type=float, default=5e-4)
    p.add_argument("--small_dim",      type=int,   default=128)
    p.add_argument("--mid_dim",        type=int,   default=128)
    p.add_argument("--large_dim",      type=int,   default=256)
    p.add_argument("--fusion_dim",     type=int,   default=256)
    p.add_argument("--dropout",        type=float, default=0.4)
    p.add_argument("--ordinal_lambda", type=float, default=0.5)
    p.add_argument("--scheduler",      type=str,   default="plateau",
                   choices=["onecycle", "plateau", "cosine"])
    p.add_argument("--patience",       type=int,   default=20)
    p.add_argument("--cosine_min_lr",  type=float, default=1e-5)
    p.add_argument("--resume",         type=str,   default=None,
                   help="Path to a state_dict to load before training (warm restart)")
    p.add_argument("--ssl_init",       type=str,   default=None,
                   help="Path to an SSL-pretrained checkpoint (artifacts/ssl_multiscale/best.pt). "
                        "Loads small/mid/large window encoder weights into the matching branches "
                        "before training the rest of the network from scratch.")
    p.add_argument("--freeze_encoders_epochs", type=int, default=0,
                   help="If >0, keep the SSL-loaded window encoders frozen for this many epochs "
                        "(linear-probe warmup), then unfreeze for full fine-tuning.")
    p.add_argument("--engineered_features", type=str, default=None,
                   help="Path to engineered features NPZ (e.g. artifacts/imu_engineered_features.npz). "
                        "Loaded features are z-scored on train and concatenated onto the pre input. "
                        "Encoder fusion adapts to the larger aux dim automatically.")
    p.add_argument("--composite",      action="store_true",
                   help="Add a 4th 'composite' skill (sum of 3 post scores: 0-9=low, 10-13=med, 14-15=high)")
    p.add_argument("--composite_only", action="store_true",
                   help="Train composite as the SOLE target (skips the 3 main skills entirely)")
    p.add_argument("--with_fft",       action="store_true",
                   help="Add a 4th parallel branch operating on per-window FFT magnitudes")
    p.add_argument("--spec_dim",       type=int,   default=128)
    p.add_argument("--skill_routing",  action="store_true",
                   help="Per-skill fusion: equanimity=mid only, clarity=mid+large, conc=all 3")
    p.add_argument("--augment",        action="store_true")
    p.add_argument("--noise_std",      type=float, default=0.05)
    p.add_argument("--mask_rate",      type=float, default=0.15)
    p.add_argument("--output_dir",     type=str,   default=OUTPUT_DIR)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--eval_only",      action="store_true")
    return p.parse_args()


def set_seed(seed: int):
    import random; random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_balanced_sampler(dataset: IMU100HzDataset, skill: str = "concentration") -> WeightedRandomSampler:
    labels  = [int(dataset.df.iloc[i][f"{skill}_label"]) for i in range(len(dataset))]
    counts  = Counter(labels)
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def make_concentration_sampler(dataset: IMU100HzDataset) -> WeightedRandomSampler:
    return make_balanced_sampler(dataset, skill="concentration")


def compute_metrics(preds: dict, trues: dict, skill_list=None) -> dict:
    skill_list = skill_list or SKILLS
    metrics, f1s = {}, []
    for s in skill_list:
        f1  = f1_score(trues[s], preds[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], preds[s])
        cm  = confusion_matrix(trues[s], preds[s], labels=[0, 1, 2])
        metrics[s] = {"macro_f1": float(f1), "accuracy": float(acc),
                      "confusion_matrix": cm.tolist()}
        f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(f1s))
    return metrics


def print_metrics(metrics: dict, tag: str = "", skill_list=None):
    skill_list = skill_list or SKILLS
    bar = "=" * 54
    print(f"\n{bar}")
    if tag: print(f"  {tag}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(bar)
    for s in skill_list:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
        for r, row in enumerate(m["confusion_matrix"]):
            print(f"    [{LABEL_NAMES[r]:6s}] {row}")
    print(bar)


@torch.no_grad()
def evaluate(model, loader, device, skill_list=None):
    skill_list = skill_list or SKILLS
    model.eval()
    all_preds = {s: [] for s in skill_list}
    all_true  = {s: [] for s in skill_list}
    for batch in loader:
        x_raw = batch["x_raw"].to(device)
        pre   = batch["pre"].to(device)
        mask  = batch["mask"].to(device)
        logits = model(x_raw, pre, mask)
        for s in skill_list:
            all_preds[s].extend(logits[s].argmax(-1).cpu().tolist())
            all_true[s].extend(batch["labels"][s])
    return compute_metrics(all_preds, all_true, skill_list)


def get_skill_list(args):
    if args.composite_only:
        return ["composite"]
    return SKILLS + (["composite"] if args.composite else [])


def build_model(args, device, aux_dim: int = 3):
    model = MultiScaleHierarchicalIMU(
        small_dim=args.small_dim,
        mid_dim=args.mid_dim,
        large_dim=args.large_dim,
        spec_dim=args.spec_dim,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        skills=get_skill_list(args),
        with_fft=args.with_fft,
        skill_routing=args.skill_routing,
        aux_dim=aux_dim,
    ).to(device)
    return model


def train(args):
    set_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not Path(NPZ_100HZ).exists():
        print(f"Cache not found: {NPZ_100HZ}")
        from imu_encoder.build_100hz_cache import build_cache
        build_cache(CSV_PATH, NPZ_100HZ, steps=96 * 500, max_ms=500_000)

    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH,
                                 engineered_npz=args.engineered_features)
    extra = ("composite",) if (args.composite or args.composite_only) else ()
    train_ds = IMU100HzDataset(x, pre, df, "train",
                               augment=args.augment,
                               noise_std=args.noise_std,
                               mask_rate=args.mask_rate,
                               extra_skills=extra)
    val_ds   = IMU100HzDataset(x, pre, df, "val",  extra_skills=extra)
    test_ds  = IMU100HzDataset(x, pre, df, "test", extra_skills=extra)

    balance_skill = "composite" if args.composite_only else "concentration"
    sampler = make_balanced_sampler(train_ds, skill=balance_skill)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    aux_dim = pre.shape[1]
    model = build_model(args, device, aux_dim=aux_dim)
    print(f"Aux input dim (pre + engineered): {aux_dim}")
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed from {args.resume}")

    if args.ssl_init:
        from imu_encoder.ssl_pretrain import load_pretrained_into_multiscale
        report = load_pretrained_into_multiscale(model, args.ssl_init, strict=True,
                                                 map_location=device)
        print(f"Loaded SSL-pretrained encoders from {args.ssl_init}")
        for branch, info in report.items():
            mk = info.get("missing_keys", []) if isinstance(info, dict) else []
            uk = info.get("unexpected_keys", []) if isinstance(info, dict) else []
            tag = "ok" if not mk and not uk else f"missing={len(mk)} unexpected={len(uk)}"
            print(f"  branch {branch:5s}: {tag}")

    encoders_frozen = False
    if args.ssl_init and args.freeze_encoders_epochs > 0:
        for branch in (model.small.window_enc,
                       model.mid.window_enc,
                       model.large.window_enc):
            for p_ in branch.parameters():
                p_.requires_grad = False
        encoders_frozen = True
        print(f"Encoders frozen for first {args.freeze_encoders_epochs} epoch(s) (linear-probe warmup)")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    skill_list = get_skill_list(args)
    print(f"Trainable params: {n_params:,}")
    print(f"Branches: small({args.small_dim}, 192win)  mid({args.mid_dim}, 96win)  "
          f"large({args.large_dim}, 48win)  fusion={args.fusion_dim}")
    print(f"Skills: {skill_list}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    if args.scheduler == "onecycle":
        total_steps  = args.epochs * len(train_loader)
        warmup_steps = int(0.06 * total_steps)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, total_steps=total_steps,
            pct_start=warmup_steps / total_steps, anneal_strategy="cos",
        )
        step_sched_every = "batch"
    elif args.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.cosine_min_lr,
        )
        step_sched_every = "epoch_nopf"
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5,
            patience=args.patience, min_lr=1e-6,
        )
        step_sched_every = "epoch"

    aug_str = f"noise={args.noise_std} mask={args.mask_rate}" if args.augment else "none"
    print(f"\nTraining {args.epochs} epochs | "
          f"train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}")
    print(f"Batch={args.batch_size} | LR={args.lr} | wd={args.weight_decay} | "
          f"scheduler={args.scheduler} | dropout={args.dropout} | augment={aug_str}\n")

    best_f1, best_epoch = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        if encoders_frozen and epoch == args.freeze_encoders_epochs + 1:
            for branch in (model.small.window_enc,
                           model.mid.window_enc,
                           model.large.window_enc):
                for p_ in branch.parameters():
                    p_.requires_grad = True
            optimizer.add_param_group({
                "params": [p for branch in (model.small.window_enc,
                                            model.mid.window_enc,
                                            model.large.window_enc)
                           for p in branch.parameters()],
                "lr": args.lr * 0.1,
                "weight_decay": args.weight_decay,
            })
            # ReduceLROnPlateau caches `min_lrs` (one per param group) at init.
            # Extend it so the newly-added encoder group is tracked too.
            if hasattr(sched, "min_lrs"):
                sched.min_lrs = list(sched.min_lrs) + [sched.min_lrs[0]]
            encoders_frozen = False
            print(f"  >> Unfroze SSL encoders at epoch {epoch} (encoder lr = {args.lr * 0.1:.2e})")

        model.train()
        epoch_loss, n_batches = 0.0, 0

        for batch in train_loader:
            x_raw  = batch["x_raw"].to(device)
            pre    = batch["pre"].to(device)
            mask   = batch["mask"].to(device)
            labels = {s: batch["labels"][s].to(device) for s in skill_list}
            soft   = {s: batch["soft"][s].to(device)   for s in skill_list}

            logits = model(x_raw, pre, mask)

            loss = sum(F.cross_entropy(logits[s], labels[s]) for s in skill_list)
            if "concentration" in skill_list:
                log_p = F.log_softmax(logits["concentration"], dim=-1)
                loss  += args.ordinal_lambda * -(soft["concentration"] * log_p).sum(-1).mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step_sched_every == "batch":
                sched.step()

            epoch_loss += loss.item()
            n_batches  += 1

        val_metrics = evaluate(model, val_loader, device, skill_list)
        val_f1 = val_metrics["overall_macro_f1"]
        if step_sched_every == "epoch":
            sched.step(val_f1)
        elif step_sched_every == "epoch_nopf":
            sched.step()
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"loss={epoch_loss/n_batches:.4f} | val_macro_F1={val_f1:.4f} | "
              f"lr={cur_lr:.2e}", end="")

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            torch.save(model.state_dict(), f"{args.output_dir}/best_model.pt")
            print(f"  --> Saved best (F1={best_f1:.4f})")
        else:
            print()

    print(f"\nDone. Best val macro F1: {best_f1:.4f} at epoch {best_epoch}")


def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, pre, df = load_100hz_data(NPZ_100HZ, CSV_PATH,
                                 engineered_npz=args.engineered_features)

    skill_list = get_skill_list(args)
    extra = ("composite",) if (args.composite or args.composite_only) else ()
    model = build_model(args, device, aux_dim=pre.shape[1])
    model.load_state_dict(torch.load(f"{args.output_dir}/best_model.pt", map_location=device))

    results = {}
    for split, ds in [("val",  IMU100HzDataset(x, pre, df, "val",  extra_skills=extra)),
                      ("test", IMU100HzDataset(x, pre, df, "test", extra_skills=extra))]:
        loader  = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        metrics = evaluate(model, loader, device, skill_list)
        print_metrics(metrics, tag=f"{split.upper()} — Multi-Scale 100Hz IMU Encoder [{args.output_dir}]",
                      skill_list=skill_list)
        if args.composite:
            base_f1 = np.mean([metrics[s]["macro_f1"] for s in SKILLS])
            print(f"  (3-skill avg, excl. composite): {base_f1:.4f}")
        results[split] = metrics
        with open(f"{args.output_dir}/{split}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_dir}/")

    t = results["test"]
    print("\n--- vs baselines (test) ---")
    if args.composite_only:
        print(f"  Multi-scale (this run):           composite={t['composite']['macro_f1']:.4f}")
    else:
        print(f"  Multi-scale (this run):           overall={t['overall_macro_f1']:.4f}  "
              f"conc={t['concentration']['macro_f1']:.4f}  "
              f"clarity={t['clarity']['macro_f1']:.4f}  "
              f"equan={t['equanimity']['macro_f1']:.4f}")
    print(f"  100Hz hierarchical (baseline):    overall=0.6017  "
          f"conc=0.5671  clarity=0.5629  equan=0.6751")
    print(f"  100Hz Config B (win_dim=256):     overall=0.6074  "
          f"conc=0.5633  clarity=0.6312  equan=0.6278")
    print(f"  100Hz skill_select ensemble:      overall=0.6232  "
          f"conc=0.5633  clarity=0.6312  equan=0.6751")
    print(f"  Skill-specific LoRA (best LLM):   overall=0.6475  "
          f"conc=0.5859  clarity=0.6790  equan=0.6778")
    print(f"  Hybrid skill_select (Exp 19 #1):  overall=0.6622  "
          f"conc=0.6066  clarity=0.7050  equan=0.6751")


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        train(args)
    print("\nEvaluating best checkpoint ...")
    run_eval(args)


if __name__ == "__main__":
    main()
