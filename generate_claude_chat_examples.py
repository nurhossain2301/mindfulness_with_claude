"""
Generate 10 stratified CoT prompt examples for manual Claude-chat testing.

Goal: before paying for ~2,664 API calls to generate training rationales, sanity-check
that the prompts elicit good reasoning + correct labels from Claude in the chat UI.

Output file format: one markdown file with 10 sections. Each section contains:
  1. A header indicating session ID, skill, and a hidden true label
  2. The full prompt (copy/paste-able as a single block) — the same CoT prompt the
     Llama LoRA sees at inference time, using the BEST prompt per skill from the
     experiments so far:
       - concentration : `cascade` variant   (Exp 28, test F1 = 0.6143)
       - clarity       : generic CoT          (Exp 12, test F1 = 0.7050)
       - equanimity    : generic CoT          (Exp 12, test F1 = 0.6566)
  3. The true label, in a separate "spoiler" block at the bottom for verification

Stratified sampling: 4 concentration, 3 clarity, 3 equanimity. Within each skill,
attempts to cover low / medium / high label classes.
"""

import numpy as np
import pandas as pd

from llm_mindfulness.dataset import load_data, SYSTEM_MSG
from llm_mindfulness.feature_to_text import (
    build_cot_prompt, build_cot_conc_variant,
)


NPZ_PATH = "artifacts/sensor_cache_steps512.npz"
CSV_PATH = "artifacts/user_session_split.csv"
OUTPUT   = "artifacts/claude_chat_examples.md"
SEED     = 17

LABEL_NAMES = ["low", "medium", "high"]


def build_prompt_for(skill: str, feat_dict: dict) -> str:
    if skill == "concentration":
        return build_cot_conc_variant(feat_dict, variant="cascade")
    return build_cot_prompt(feat_dict, skill)


def stratified_pick(df: pd.DataFrame, plan: dict, rng: np.random.Generator) -> list:
    """
    plan = { skill: { label_int: n_examples } }
    Returns list of (session_idx, skill, label_int) tuples.
    """
    out = []
    for skill, label_counts in plan.items():
        for lbl, n in label_counts.items():
            pool = df[df[f"{skill}_label"] == lbl].index.tolist()
            if len(pool) < n:
                raise ValueError(f"Not enough sessions for {skill}={lbl}: have {len(pool)} need {n}")
            chosen = rng.choice(pool, size=n, replace=False).tolist()
            for idx in chosen:
                out.append((int(idx), skill, int(lbl)))
    rng.shuffle(out)
    return out


def main():
    features, feature_names, df = load_data(NPZ_PATH, CSV_PATH)
    rng = np.random.default_rng(SEED)

    plan = {
        "concentration": {0: 2, 1: 1, 2: 1},   # 4 examples, more low (the hardest class)
        "clarity":       {0: 1, 1: 1, 2: 1},   # 3 examples
        "equanimity":    {0: 1, 1: 1, 2: 1},   # 3 examples
    }
    picks = stratified_pick(df, plan, rng)
    assert len(picks) == 10

    lines = []
    lines.append("# 10 CoT Prompt Examples — Claude Chat Validation\n")
    lines.append(f"Generated from `{CSV_PATH}` (seed={SEED}).\n")
    lines.append("**How to use:** for each example below, copy the entire prompt block "
                 "into a *new* Claude chat. Compare Claude's final answer to the hidden "
                 "true label at the bottom of the section. The goal is to see whether "
                 "Claude's zero-shot reasoning produces correct labels on this task "
                 "before we commit to generating ~2,664 rationales via the API for "
                 "fine-tuning.\n")
    lines.append("**Prompt sources (best per skill from experiments):**\n")
    lines.append("- *concentration* → `cascade` variant (Exp 28, test F1 = 0.6143)")
    lines.append("- *clarity* → generic CoT (Exp 12, test F1 = 0.7050)")
    lines.append("- *equanimity* → generic CoT (Exp 12, test F1 = 0.6566)\n")
    lines.append("**System message used by the Llama LoRA (for context — Claude will see "
                 "it as part of the prompt body):**\n")
    lines.append(f"> {SYSTEM_MSG}\n")
    lines.append("---\n")

    for i, (sess_idx, skill, true_lbl) in enumerate(picks, start=1):
        row = df.iloc[sess_idx]
        feat_dict = dict(zip(feature_names, features[sess_idx].tolist()))
        prompt = build_prompt_for(skill, feat_dict)
        true_name = LABEL_NAMES[true_lbl]

        lines.append(f"## Example {i} — `{skill}`  ·  session idx {sess_idx}  ·  split = `{row['split']}`")
        lines.append("")
        lines.append("**Copy the block below into a new Claude chat:**")
        lines.append("")
        lines.append("````")
        lines.append(f"[SYSTEM]\n{SYSTEM_MSG}")
        lines.append("")
        lines.append(f"[USER]\n{prompt}")
        lines.append("````")
        lines.append("")
        lines.append("<details>")
        lines.append(f"<summary>True label (click to reveal)</summary>")
        lines.append("")
        lines.append(f"**{skill} = {true_name}** (class {true_lbl})")
        lines.append("</details>")
        lines.append("")
        lines.append("---\n")

    with open(OUTPUT, "w") as f:
        f.write("\n".join(lines))

    print(f"Wrote {len(picks)} examples to {OUTPUT}")
    print("\nBreakdown:")
    by_skill = {}
    for _, s, lbl in picks:
        by_skill.setdefault(s, []).append(LABEL_NAMES[lbl])
    for s, labels in by_skill.items():
        from collections import Counter
        print(f"  {s:15s}  {dict(Counter(labels))}")


if __name__ == "__main__":
    main()
