"""
Option B: Separate LoRA per skill.

Trains one LoRA model per skill on that skill's examples only:
  - concentration: balanced sampler + ordinal auxiliary loss
  - clarity:       vanilla CE
  - equanimity:    vanilla CE

Then evaluates each model on its skill's val/test examples sequentially
(one model in memory at a time) and reports combined metrics.

Usage:
    python run_llm_per_skill.py              # train all 3 + combined eval
    python run_llm_per_skill.py --eval_only  # skip training, eval existing checkpoints
"""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from llm_mindfulness.dataset import MindfulnessLLMDataset, SKILLS, load_data
from llm_mindfulness.evaluate import generate_predictions, compute_metrics, print_metrics

NPZ_PATH = "artifacts/sensor_cache_steps512.npz"
CSV_PATH = "artifacts/user_session_split.csv"
MODEL_ID  = "meta-llama/Meta-Llama-3.1-8B-Instruct"
PER_SKILL_BASE = "artifacts/llm_lora_per_skill"

# Loss config per skill
SKILL_CONFIG = {
    "concentration": ["--balanced", "--ordinal", "--ordinal_lambda", "0.5"],
    "clarity":       [],
    "equanimity":    [],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-4)
    return p.parse_args()


def train_all_skills(args):
    for skill in SKILLS:
        out_dir = f"{PER_SKILL_BASE}/{skill}"
        print(f"\n{'='*65}")
        print(f"  Training {skill.upper()} model → {out_dir}")
        print(f"{'='*65}\n")

        cmd = [
            sys.executable, "run_llm_lora.py",
            "--single_skill", skill,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
        ] + SKILL_CONFIG[skill]

        import subprocess
        result = subprocess.run(cmd, check=True)
        if result.returncode != 0:
            print(f"ERROR: training {skill} failed with code {result.returncode}")
            sys.exit(1)


def evaluate_combined():
    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)

    tokenizer = AutoTokenizer.from_pretrained(
        f"{PER_SKILL_BASE}/concentration/best_model", use_fast=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    combined_preds = {"val": {s: [] for s in SKILLS}, "test": {s: [] for s in SKILLS}}
    combined_trues = {"val": {s: [] for s in SKILLS}, "test": {s: [] for s in SKILLS}}

    for skill in SKILLS:
        model_dir = f"{PER_SKILL_BASE}/{skill}/best_model"
        print(f"\n{'─'*55}")
        print(f"  Loading {skill} model from {model_dir} ...")

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_dir)
        model.eval()
        device = next(model.parameters()).device

        for split_name in ["val", "test"]:
            ds = MindfulnessLLMDataset(
                features, feature_names, df, tokenizer,
                split=split_name, max_length=768, single_skill=skill,
            )
            preds, trues = generate_predictions(model, tokenizer, ds, device, batch_size=8)
            combined_preds[split_name][skill] = preds[skill]
            combined_trues[split_name][skill] = trues[skill]

        del model, base_model
        torch.cuda.empty_cache()

    Path(PER_SKILL_BASE).mkdir(parents=True, exist_ok=True)
    for split_name in ["val", "test"]:
        metrics = compute_metrics(combined_preds[split_name], combined_trues[split_name])
        print(f"\n{'─'*55}")
        print(f"  {split_name.upper()} SET — COMBINED PER-SKILL")
        print_metrics(metrics)
        with open(f"{PER_SKILL_BASE}/{split_name}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)


if __name__ == "__main__":
    args = parse_args()
    if not args.eval_only:
        train_all_skills(args)
    print("\nEvaluating combined per-skill models ...")
    evaluate_combined()
