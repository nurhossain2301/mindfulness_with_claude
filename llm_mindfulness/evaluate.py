"""
Evaluation: generate single-skill predictions and compute per-skill metrics.
"""

import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from .feature_to_text import LABEL_NAMES, build_prompt, build_cascaded_prompt, parse_answer_single
from .dataset import SKILLS, LABEL_COL, LABEL_NAME_COL, SYSTEM_MSG


def generate_predictions(model, tokenizer, dataset, device, batch_size=8, max_new_tokens=8):
    """Generate one prediction per (session, skill) and collect per-skill results."""
    model.eval()
    all_preds = {s: [] for s in SKILLS}
    all_true  = {s: [] for s in SKILLS}

    for i in range(0, len(dataset), batch_size):
        batch_indices = list(range(i, min(i + batch_size, len(dataset))))

        prompts, trues, skills = [], [], []
        for idx in batch_indices:
            sess_idx, skill = dataset.index[idx]
            row = dataset.df.iloc[sess_idx]
            feat_dict = dict(zip(dataset.feature_names, dataset.features[sess_idx].tolist()))

            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_prompt(feat_dict, skill)},
            ]
            prompts.append(
                tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
            trues.append(int(row[f"{skill}_label"]))
            skills.append(skill)

        enc = tokenizer(
            prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=768,
        ).to(device)

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        input_len = enc["input_ids"].shape[1]
        for j, idx in enumerate(batch_indices):
            decoded = tokenizer.decode(out[j][input_len:], skip_special_tokens=True)
            pred = parse_answer_single(decoded)
            skill = skills[j]
            all_preds[skill].append(pred)
            all_true[skill].append(trues[j])

    return all_preds, all_true


def generate_cascaded_predictions(model, tokenizer, dataset, device,
                                   batch_size=8, max_new_tokens=8):
    """
    Two-pass inference for the cascaded model:
      Pass 1 — predict clarity and equanimity with standard prompts
      Pass 2 — predict concentration using cascaded prompt with Pass 1 predictions as context
    """
    model.eval()
    n = len(dataset.df)
    feat_dicts = [
        dict(zip(dataset.feature_names, dataset.features[i].tolist()))
        for i in range(n)
    ]
    true_labels = {s: [int(dataset.df.iloc[i][LABEL_COL[s]]) for i in range(n)] for s in SKILLS}

    def _batch_infer(prompts):
        enc = tokenizer(
            prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=3072,
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        inp_len = enc["input_ids"].shape[1]
        return [
            parse_answer_single(tokenizer.decode(out[j][inp_len:], skip_special_tokens=True))
            for j in range(len(prompts))
        ]

    pred_labels = {}

    # Pass 1: clarity and equanimity
    for skill in ["clarity", "equanimity"]:
        preds = []
        for i in range(0, n, batch_size):
            batch_fds = feat_dicts[i: i + batch_size]
            prompts = []
            for fd in batch_fds:
                messages = [
                    {"role": "system", "content": SYSTEM_MSG},
                    {"role": "user",   "content": build_prompt(fd, skill)},
                ]
                prompts.append(
                    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                )
            preds.extend(_batch_infer(prompts))
        pred_labels[skill] = preds

    # Pass 2: concentration with cascaded context
    conc_preds = []
    for i in range(0, n, batch_size):
        batch_fds   = feat_dicts[i: i + batch_size]
        batch_clar  = [LABEL_NAMES[pred_labels["clarity"][j]]    for j in range(i, min(i + batch_size, n))]
        batch_equa  = [LABEL_NAMES[pred_labels["equanimity"][j]] for j in range(i, min(i + batch_size, n))]
        prompts = []
        for fd, clar, equa in zip(batch_fds, batch_clar, batch_equa):
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user",   "content": build_cascaded_prompt(fd, clar, equa)},
            ]
            prompts.append(
                tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        conc_preds.extend(_batch_infer(prompts))
    pred_labels["concentration"] = conc_preds

    return pred_labels, true_labels


def compute_metrics(preds: dict, trues: dict) -> dict:
    metrics = {}
    macro_f1s = []
    for s in SKILLS:
        f1  = f1_score(trues[s], preds[s], average="macro", zero_division=0)
        acc = accuracy_score(trues[s], preds[s])
        cm  = confusion_matrix(trues[s], preds[s], labels=[0, 1, 2])
        metrics[s] = {"macro_f1": f1, "accuracy": acc, "confusion_matrix": cm.tolist()}
        macro_f1s.append(f1)
    metrics["overall_macro_f1"] = float(np.mean(macro_f1s))
    return metrics


def print_metrics(metrics: dict):
    print(f"\n{'='*55}")
    print(f"  Overall macro F1: {metrics['overall_macro_f1']:.4f}")
    print(f"{'='*55}")
    for s in SKILLS:
        m = metrics[s]
        print(f"  {s:15s}  F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")
        for row_idx, row in enumerate(m["confusion_matrix"]):
            print(f"    [{LABEL_NAMES[row_idx]:6s}] {row}")
    print(f"{'='*55}\n")
