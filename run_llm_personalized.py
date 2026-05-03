"""
Personalized Mixture-of-Adapters for mindfulness prediction.

Architecture
------------
  base_model (frozen)
    └── global LoRA  (rank=16, loaded from pre-trained, frozen)
    └── user LoRA    (rank=4,  trained per user on their own sessions)

  At inference:
    output = base(x) + global_delta(x) + α_u * user_delta(x)

  α_u is found via grid search on a held-out user slice using
  in-place scaling of the user LoRA B matrices.

Training phases
---------------
  Phase 1 – global adapter already done → merge into base weights once.
  Phase 2 – per-user adapter: for each train user, freeze merged base,
             train a rank-4 LoRA, then find optimal α_u.
  Phase 3 – few-shot: for val/test users, adapt K sessions → user LoRA + α.

Evaluation modes
----------------
  global_only   – merged base (no user adapter)           [baseline]
  personalized  – merged base + user LoRA @ α_u           [train users]
  few_shot_K    – adapt first K val/test sessions, eval rest

Usage
-----
  python run_llm_personalized.py                 # full pipeline
  python run_llm_personalized.py --eval_only     # skip training, load saved adapters
  python run_llm_personalized.py --few_shot_k 3  # few-shot K=3
"""

import argparse
import gc
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from llm_mindfulness.dataset import collate_fn, load_data, SKILLS
from llm_mindfulness.evaluate import compute_metrics, print_metrics, generate_predictions
from llm_mindfulness.personalized_dataset import SessionSkillDataset

# ── paths ─────────────────────────────────────────────────────────────────────
MODEL_ID            = "meta-llama/Meta-Llama-3.1-8B-Instruct"
GLOBAL_ADAPTER_PATH = "artifacts/llm_lora/best_model"
MERGED_BASE_PATH    = "artifacts/llm_personalized/merged_global"
USER_ADAPTERS_DIR   = "artifacts/llm_personalized/user_adapters"
NPZ_PATH            = "artifacts/sensor_cache_steps512.npz"
CSV_PATH            = "artifacts/user_session_split.csv"
OUTPUT_DIR          = "artifacts/llm_personalized"

DEFAULTS = dict(
    user_lora_r=4,
    user_lora_alpha=8,
    user_lora_dropout=0.05,
    user_epochs=5,
    user_lr=1e-4,
    few_shot_k=5,
    max_length=768,
    min_sessions=3,   # skip user adapter if fewer train sessions
    gate_search_frac=0.25,  # fraction of user sessions held out for gate search
    seed=42,
)

GATE_CANDIDATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


# ── helpers ───────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    import random; random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def get_user_data(features, feature_names, df, user_id, split):
    """Return (features_subset, df_subset) for one user in one split."""
    mask = (df["split"] == split) & (df["user_id"] == user_id)
    return features[mask.values], df[mask]


def user_collate(pad_id):
    return partial(collate_fn, pad_token_id=pad_id)


# ── gate: scale user LoRA B matrices by alpha ─────────────────────────────────

def _scale_lora_b(model, alpha: float):
    """
    Scale every active LoRA B matrix by alpha.
    lora_B values are nn.Linear modules — access .weight for the tensor.
    """
    for module in model.modules():
        if hasattr(module, "lora_B"):
            for adapter_name, linear in module.lora_B.items():
                key = (id(module), adapter_name)
                if not hasattr(module, "_orig_lora_b"):
                    module._orig_lora_b = {}
                if key not in module._orig_lora_b:
                    module._orig_lora_b[key] = linear.weight.data.clone()
                linear.weight.data = module._orig_lora_b[key] * alpha


def _restore_lora_b(model):
    for module in model.modules():
        if hasattr(module, "lora_B") and hasattr(module, "_orig_lora_b"):
            for adapter_name, linear in module.lora_B.items():
                key = (id(module), adapter_name)
                if key in module._orig_lora_b:
                    linear.weight.data = module._orig_lora_b[key]


def find_optimal_gate(model, tokenizer, gate_ds, device) -> float:
    """Grid-search α ∈ GATE_CANDIDATES using a small held-out user slice."""
    from sklearn.metrics import f1_score as sk_f1
    if len(gate_ds) == 0:
        return 1.0
    best_f1, best_alpha = -1.0, 1.0
    for alpha in GATE_CANDIDATES:
        _scale_lora_b(model, alpha)
        preds, trues = _eval_dataset(model, tokenizer, gate_ds, device)
        _restore_lora_b(model)
        f1s = [
            sk_f1(trues[s], preds[s], average="macro", zero_division=0)
            for s in SKILLS if len(preds[s]) > 0
        ]
        f1 = float(np.mean(f1s)) if f1s else 0.0
        if f1 > best_f1:
            best_f1, best_alpha = f1, alpha
    return best_alpha


def _eval_dataset(model, tokenizer, ds, device, max_new_tokens=8):
    """Thin wrapper around generate_predictions that works with SessionSkillDataset."""
    model.eval()
    all_preds = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}

    from llm_mindfulness.feature_to_text import build_prompt, parse_answer_single
    from llm_mindfulness.dataset import SYSTEM_MSG

    for i in range(0, len(ds), 8):
        batch_idx = list(range(i, min(i + 8, len(ds))))
        prompts, trues, skills = [], [], []
        for idx in batch_idx:
            sess_i, skill = ds.index[idx]
            row = ds.df.iloc[sess_i]
            fd = dict(zip(ds.feature_names, ds.features[sess_i].tolist()))
            msgs = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_prompt(fd, skill)},
            ]
            prompts.append(tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            ))
            trues.append(int(row[f"{skill}_label"]))
            skills.append(skill)

        enc = tokenizer(
            prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=768,
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        inp_len = enc["input_ids"].shape[1]
        for j in range(len(batch_idx)):
            decoded = tokenizer.decode(out[j][inp_len:], skip_special_tokens=True)
            all_preds[skills[j]].append(parse_answer_single(decoded))
            all_true[skills[j]].append(trues[j])

    return all_preds, all_true


# ── phase 1: merge global adapter into base weights ───────────────────────────

def phase1_merge_global(force: bool = False):
    if Path(MERGED_BASE_PATH).exists() and not force:
        print(f"Merged base already exists at {MERGED_BASE_PATH}, skipping merge.")
        return

    print("Loading base model + global adapter ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    peft_model = PeftModel.from_pretrained(base, GLOBAL_ADAPTER_PATH)
    print("Merging global LoRA into base weights ...")
    merged = peft_model.merge_and_unload()
    Path(MERGED_BASE_PATH).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(MERGED_BASE_PATH)
    print(f"Saved merged base to {MERGED_BASE_PATH}")


def load_merged_base():
    print("Loading merged base model ...")
    model = AutoModelForCausalLM.from_pretrained(
        MERGED_BASE_PATH, torch_dtype=torch.float16, device_map="auto"
    )
    return model


# ── phase 2: per-user adapter training ───────────────────────────────────────

def _make_user_lora_config(args):
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.user_lora_r,
        lora_alpha=args.user_lora_alpha,
        lora_dropout=args.user_lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )


def _train_adapter_on_sessions(peft_model, tokenizer, feats, df_sub,
                                feature_names, args, device):
    """Train the active LoRA adapter on the given sessions."""
    ds = SessionSkillDataset(feats, feature_names, df_sub, tokenizer, args.max_length)
    loader = DataLoader(
        ds, batch_size=2, shuffle=True,
        collate_fn=partial(collate_fn, pad_token_id=tokenizer.pad_token_id),
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, peft_model.parameters()),
        lr=args.user_lr, weight_decay=0.01,
    )
    total_steps = max(1, len(loader)) * args.user_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )
    for _ in range(args.user_epochs):
        peft_model.train()
        for batch in loader:
            out = peft_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, peft_model.parameters()), 1.0
            )
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
    del optimizer, scheduler, loader, ds
    torch.cuda.empty_cache(); gc.collect()


def phase2_train_all_users(features, feature_names, df, tokenizer, args):
    """
    Load merged base ONCE, then swap LoRA adapters between users to avoid
    repeated model reloads and GPU memory fragmentation.
    """
    Path(USER_ADAPTERS_DIR).mkdir(parents=True, exist_ok=True)
    gate_registry = {}

    train_users = df[df["split"] == "train"]["user_id"].unique()
    print(f"\nPhase 2: training user adapters for {len(train_users)} users ...\n")

    # Load model once and wrap with initial LoRA
    merged = load_merged_base()
    device = next(merged.parameters()).device
    peft_model = get_peft_model(merged, _make_user_lora_config(args))
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable()

    for i, uid in enumerate(train_users):
        u_feats, u_df = get_user_data(features, feature_names, df, uid, "train")
        n_sessions = len(u_df)

        if n_sessions < args.min_sessions:
            print(f"  [{i+1}/{len(train_users)}] user {uid[:8]}... | {n_sessions} sessions — skipping")
            gate_registry[uid] = 0.0
            continue

        adapter_path = f"{USER_ADAPTERS_DIR}/{uid}"
        if Path(adapter_path).exists():
            with open(f"{adapter_path}/gate.json") as f:
                gate_registry[uid] = json.load(f)["alpha"]
            print(f"  [{i+1}/{len(train_users)}] user {uid[:8]}... | loaded (α={gate_registry[uid]:.2f})")
            continue

        print(f"  [{i+1}/{len(train_users)}] user {uid[:8]}... | {n_sessions} sessions", end="", flush=True)

        # Reset adapter weights for this user (delete + re-add = fresh init)
        if i > 0:
            peft_model.delete_adapter("default")
            peft_model.add_adapter("default", _make_user_lora_config(args))
            peft_model.set_adapter("default")
            peft_model.enable_input_require_grads()

        # Split sessions: train / gate-search holdout
        n_gate  = max(1, int(n_sessions * args.gate_search_frac))
        n_train = n_sessions - n_gate
        train_df,  gate_df   = u_df.iloc[:n_train],    u_df.iloc[n_train:]
        train_feats, gate_feats = u_feats[:n_train], u_feats[n_train:]

        _train_adapter_on_sessions(peft_model, tokenizer,
                                   train_feats, train_df, feature_names, args, device)

        # Gate search
        gate_ds = SessionSkillDataset(gate_feats, feature_names, gate_df, tokenizer)
        alpha = find_optimal_gate(peft_model, tokenizer, gate_ds, device)
        del gate_ds; gc.collect()

        # Save adapter + gate
        peft_model.save_pretrained(adapter_path)
        with open(f"{adapter_path}/gate.json", "w") as f:
            json.dump({"alpha": alpha, "n_sessions": n_sessions}, f)
        gate_registry[uid] = alpha
        print(f"  α={alpha:.2f}")

        torch.cuda.empty_cache(); gc.collect()

    del peft_model, merged
    torch.cuda.empty_cache(); gc.collect()

    with open(f"{OUTPUT_DIR}/gate_registry.json", "w") as f:
        json.dump(gate_registry, f, indent=2)
    return gate_registry


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate_global_only(features, feature_names, df, tokenizer, device):
    """Baseline: merged global model with no user adapter."""
    print("\n--- Evaluating: GLOBAL ONLY ---")
    merged = load_merged_base()
    merged.eval()

    results = {}
    for split in ["val", "test"]:
        mask = df["split"] == split
        ds = SessionSkillDataset(
            features[mask.values], feature_names,
            df[mask], tokenizer
        )
        preds, trues = _eval_dataset(merged, tokenizer, ds, device)
        metrics = compute_metrics(preds, trues)
        results[split] = metrics
        print(f"\n[{split.upper()}]")
        print_metrics(metrics)

    del merged; torch.cuda.empty_cache()
    return results


def evaluate_personalized(features, feature_names, df, tokenizer, gate_registry, device, args):
    """
    For each val/test user: load their user adapter (if available → few-shot),
    otherwise fall back to global only.
    Reports:
      - train users with full user adapter
      - val/test users with few-shot adaptation (first few_shot_k sessions)
    """
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    all_results = {}

    for split in ["val", "test"]:
        split_users = df[df["split"] == split]["user_id"].unique()
        split_preds = {s: [] for s in SKILLS}
        split_trues = {s: [] for s in SKILLS}

        print(f"\n--- Evaluating PERSONALIZED on {split.upper()} ({len(split_users)} users) ---")

        for uid in split_users:
            u_feats, u_df = get_user_data(features, feature_names, df, uid, split)
            n = len(u_df)

            # Few-shot split: first K for adaptation, rest for eval
            k = min(args.few_shot_k, n - 1)
            adapt_df    = u_df.iloc[:k]
            adapt_feats = u_feats[:k]
            eval_df     = u_df.iloc[k:]
            eval_feats  = u_feats[k:]

            if len(eval_df) == 0:
                print(f"  {uid[:8]}... | only {n} session(s) — skipping eval")
                continue

            # Load merged base + user adapter
            merged = load_merged_base()
            args._feature_names = feature_names

            if k >= 1:
                # Adapt on first K sessions
                peft_model = get_peft_model(merged, _make_user_lora_config(args))
                peft_model.enable_input_require_grads()
                peft_model.gradient_checkpointing_enable()
                _train_adapter_on_sessions(
                    peft_model, tokenizer, adapt_feats, adapt_df,
                    feature_names, args, next(merged.parameters()).device,
                )
                gate_ds = SessionSkillDataset(adapt_feats, feature_names, adapt_df, tokenizer)
                alpha = find_optimal_gate(peft_model, tokenizer, gate_ds,
                                          next(merged.parameters()).device)
                model_to_eval = peft_model
            else:
                model_to_eval = merged
                alpha = 0.0

            # Apply learned gate and evaluate
            _scale_lora_b(model_to_eval, alpha) if k >= 1 else None
            eval_ds = SessionSkillDataset(eval_feats, feature_names, eval_df, tokenizer)
            preds, trues = _eval_dataset(model_to_eval, tokenizer, eval_ds,
                                         device=next(model_to_eval.parameters()).device)
            if k >= 1:
                _restore_lora_b(model_to_eval)

            for s in SKILLS:
                split_preds[s].extend(preds[s])
                split_trues[s].extend(trues[s])

            n_eval = len(eval_df)
            print(f"  {uid[:8]}... | adapt={k} eval={n_eval} α={alpha:.2f}")

            del model_to_eval, merged
            torch.cuda.empty_cache()

        if any(len(v) > 0 for v in split_preds.values()):
            metrics = compute_metrics(split_preds, split_trues)
            all_results[split] = metrics
            print(f"\n[{split.upper()} — Personalized few-shot K={args.few_shot_k}]")
            print_metrics(metrics)
            with open(f"{OUTPUT_DIR}/{split}_personalized_metrics.json", "w") as f:
                json.dump(metrics, f, indent=2, default=str)

    return all_results


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--skip_merge", action="store_true",
                   help="Skip phase 1 if merged base already exists")
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer()
    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)
    args._feature_names = feature_names

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if not args.eval_only:
        # Phase 1: merge global LoRA into base
        phase1_merge_global(force=False)

        # Phase 2: per-user adapters for train users
        gate_registry = phase2_train_all_users(features, feature_names, df, tokenizer, args)
    else:
        with open(f"{OUTPUT_DIR}/gate_registry.json") as f:
            gate_registry = json.load(f)

    # Evaluate global-only baseline
    global_results = evaluate_global_only(features, feature_names, df, tokenizer, device)
    with open(f"{OUTPUT_DIR}/global_only_metrics.json", "w") as f:
        json.dump(global_results, f, indent=2, default=str)

    # Evaluate personalized (few-shot for val/test users)
    personalized_results = evaluate_personalized(
        features, feature_names, df, tokenizer, gate_registry, device, args
    )

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Method':<35} {'Val F1':>8} {'Test F1':>8}")
    print(f"  {'-'*35} {'-'*8} {'-'*8}")
    print(f"  {'Global LoRA (no personalization)':<35} "
          f"{global_results.get('val', {}).get('overall_macro_f1', 0):.4f}  "
          f"{global_results.get('test', {}).get('overall_macro_f1', 0):.4f}")
    print(f"  {'Personalized (few-shot K=' + str(args.few_shot_k) + ')':<35} "
          f"{personalized_results.get('val', {}).get('overall_macro_f1', 0):.4f}  "
          f"{personalized_results.get('test', {}).get('overall_macro_f1', 0):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
