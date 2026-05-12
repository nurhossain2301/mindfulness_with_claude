"""
Cross-skill cascaded evaluation using the skill-specific LoRA model (best model).

Strategy:
  Pass 1 — predict clarity and equanimity with standard prompts
  Pass 2 — predict concentration using predicted clarity/equanimity as context

Also runs oracle cascading (true clarity/equanimity labels injected) to show
the upper bound if Pass 1 were perfect.

Usage:
    python run_llm_ss_cascaded.py
    python run_llm_ss_cascaded.py --oracle_only
    python run_llm_ss_cascaded.py --predicted_only
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from llm_mindfulness.dataset import MindfulnessLLMDataset, load_data
from llm_mindfulness.evaluate import (
    generate_predictions, generate_cascaded_predictions, compute_metrics, print_metrics
)

NPZ_PATH   = "artifacts/sensor_cache_steps512.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
SS_MODEL   = "artifacts/llm_lora_skill_specific/best_model"
OUTPUT_DIR = "artifacts/llm_lora_ss_cascaded"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle_only",    action="store_true")
    p.add_argument("--predicted_only", action="store_true")
    p.add_argument("--batch_size", type=int, default=8)
    return p.parse_args()


def load_model():
    print(f"Loading tokenizer from {SS_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(SS_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base model (FP16) ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    )
    print("Loading skill-specific LoRA adapter ...")
    model = PeftModel.from_pretrained(base_model, SS_MODEL)
    model.eval()
    return model, tokenizer


def run_eval(model, tokenizer, features, feature_names, df, split, mode, batch_size):
    ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                split=split, max_length=768)
    device = next(model.parameters()).device

    if mode == "baseline":
        preds, trues = generate_predictions(model, tokenizer, ds, device, batch_size=batch_size)
    else:
        oracle = (mode == "oracle")
        preds, trues = generate_cascaded_predictions(
            model, tokenizer, ds, device, batch_size=batch_size, oracle=oracle
        )

    metrics = compute_metrics(preds, trues)
    label = {"baseline": "BASELINE (standard prompts)",
             "predicted": "CASCADED — predicted context",
             "oracle":    "CASCADED — oracle context (upper bound)"}[mode]
    print(f"\n{'='*60}")
    print(f"  {split.upper()} SET — {label}")
    print_metrics(metrics)
    return metrics


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)
    model, tokenizer = load_model()

    modes = []
    if not args.oracle_only:
        modes += ["baseline", "predicted"]
    if not args.predicted_only:
        modes += ["oracle"]
    # deduplicate while preserving order
    seen = set()
    modes = [m for m in modes if not (m in seen or seen.add(m))]

    all_results = {}
    for split in ["val", "test"]:
        all_results[split] = {}
        for mode in modes:
            metrics = run_eval(model, tokenizer, features, feature_names, df,
                               split, mode, args.batch_size)
            all_results[split][mode] = metrics
            with open(f"{OUTPUT_DIR}/{split}_{mode}_metrics.json", "w") as f:
                json.dump(metrics, f, indent=2, default=str)

    # Print delta summary
    print(f"\n{'='*60}")
    print("  CONCENTRATION F1 DELTA SUMMARY")
    print(f"{'='*60}")
    for split in ["val", "test"]:
        r = all_results[split]
        if "baseline" in r and "predicted" in r:
            base = r["baseline"]["concentration"]["macro_f1"]
            pred = r["predicted"]["concentration"]["macro_f1"]
            print(f"  {split.upper():4s}  baseline={base:.4f}  predicted={pred:.4f}  "
                  f"delta={pred-base:+.4f}")
        if "baseline" in r and "oracle" in r:
            base = r["baseline"]["concentration"]["macro_f1"]
            orac = r["oracle"]["concentration"]["macro_f1"]
            print(f"  {split.upper():4s}  baseline={base:.4f}  oracle={orac:.4f}    "
                  f"delta={orac-base:+.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
