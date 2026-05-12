"""
Zero-shot Chain-of-Thought evaluation using the skill-specific LoRA model.

The CoT prompt guides the model through 4 structured reasoning steps:
  1. Accelerometer patterns → body movement / stillness
  2. Gyroscope patterns    → postural stability / micro-movements
  3. Combined inference    → what this implies about [skill]
  4. Final answer          → low / medium / high

Answers are extracted via parse_cot_answer: looks for "Answer:" marker first,
then falls back to the last label word in the generated text.

Results are compared directly against the standard (non-CoT) prompt baseline
using the same model so differences are solely due to the prompt format.

Usage:
    python run_llm_cot.py
    python run_llm_cot.py --max_new_tokens 200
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
    generate_predictions, generate_cot_predictions,
    generate_cot_skill_predictions, compute_metrics, print_metrics,
)

NPZ_PATH   = "artifacts/sensor_cache_steps512.npz"
CSV_PATH   = "artifacts/user_session_split.csv"
MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
SS_MODEL   = "artifacts/llm_lora_skill_specific/best_model"
OUTPUT_DIR = "artifacts/llm_cot"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max_new_tokens", type=int, default=150,
                   help="Max tokens for CoT generation (default 150)")
    p.add_argument("--batch_size",     type=int, default=4,
                   help="Batch size for CoT inference (smaller due to longer outputs)")
    return p.parse_args()


def main():
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from {SS_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(SS_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base model (FP16) ...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    )
    print(f"Loading skill-specific LoRA adapter ...")
    model = PeftModel.from_pretrained(base, SS_MODEL)
    model.eval()
    device = next(model.parameters()).device

    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    all_results = {}

    for split in ["val", "test"]:
        ds = MindfulnessLLMDataset(features, feature_names, df, tokenizer,
                                   split=split, max_length=1024)
        all_results[split] = {}

        # Standard prompt baseline
        print(f"\n{'='*60}")
        print(f"  {split.upper()} — Standard prompt (baseline)")
        print(f"{'='*60}")
        preds, trues = generate_predictions(model, tokenizer, ds, device,
                                            batch_size=args.batch_size * 2)
        metrics = compute_metrics(preds, trues)
        print_metrics(metrics)
        all_results[split]["standard"] = metrics
        with open(f"{OUTPUT_DIR}/{split}_standard_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        # Zero-shot CoT
        print(f"\n{'='*60}")
        print(f"  {split.upper()} — Zero-shot CoT (max_new_tokens={args.max_new_tokens})")
        print(f"{'='*60}")
        preds, trues = generate_cot_predictions(model, tokenizer, ds, device,
                                                batch_size=args.batch_size,
                                                max_new_tokens=args.max_new_tokens)
        metrics = compute_metrics(preds, trues)
        print_metrics(metrics)
        all_results[split]["cot"] = metrics
        with open(f"{OUTPUT_DIR}/{split}_cot_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        # Skill-specific CoT
        print(f"\n{'='*60}")
        print(f"  {split.upper()} — Skill-specific CoT (max_new_tokens={args.max_new_tokens})")
        print(f"{'='*60}")
        preds, trues = generate_cot_skill_predictions(model, tokenizer, ds, device,
                                                      batch_size=args.batch_size,
                                                      max_new_tokens=args.max_new_tokens)
        metrics = compute_metrics(preds, trues)
        print_metrics(metrics)
        all_results[split]["cot_skill"] = metrics
        with open(f"{OUTPUT_DIR}/{split}_cot_skill_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)

    # Delta summary
    print(f"\n{'='*60}")
    print("  DELTA SUMMARY vs STANDARD")
    print(f"{'='*60}")
    for split in ["val", "test"]:
        std = all_results[split]["standard"]
        for key, label in [("cot", "generic CoT  "), ("cot_skill", "skill CoT    ")]:
            m = all_results[split][key]
            d_ov   = m["overall_macro_f1"]           - std["overall_macro_f1"]
            d_conc = m["concentration"]["macro_f1"]  - std["concentration"]["macro_f1"]
            d_clar = m["clarity"]["macro_f1"]        - std["clarity"]["macro_f1"]
            d_equa = m["equanimity"]["macro_f1"]     - std["equanimity"]["macro_f1"]
            print(f"  {split.upper()} {label}  overall={d_ov:+.4f}  "
                  f"conc={d_conc:+.4f}  clarity={d_clar:+.4f}  equan={d_equa:+.4f}")
    print(f"{'='*60}\n")

    with open(f"{OUTPUT_DIR}/summary.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"Results saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
