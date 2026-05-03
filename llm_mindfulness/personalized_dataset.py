"""
Dataset for per-user or arbitrary-subset fine-tuning.
Takes pre-filtered df + features — no split logic here.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .feature_to_text import build_prompt, build_answer
from .dataset import SKILLS, LABEL_COL, LABEL_NAME_COL, SYSTEM_MSG


class SessionSkillDataset(Dataset):
    """
    One example per (session × skill) for an arbitrary subset of sessions.
    Used for per-user adapter training and few-shot adaptation.
    """
    def __init__(self, features: np.ndarray, feature_names: list,
                 df: pd.DataFrame, tokenizer, max_length: int = 768):
        self.features = features
        self.feature_names = list(feature_names)
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.index = [
            (sess_idx, skill)
            for sess_idx in range(len(self.df))
            for skill in SKILLS
        ]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sess_idx, skill = self.index[idx]
        row = self.df.iloc[sess_idx]
        feat_dict = dict(zip(self.feature_names, self.features[sess_idx].tolist()))

        prompt_text = build_prompt(feat_dict, skill)
        answer = build_answer(row[LABEL_NAME_COL[skill]])

        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt_text},
            {"role": "assistant", "content": answer},
        ]
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        tokenized = self.tokenizer(
            full_text, truncation=True, max_length=self.max_length,
            padding=False, return_tensors=None,
        )
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]

        prompt_text_only = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        prompt_len = len(self.tokenizer(
            prompt_text_only, truncation=True, max_length=self.max_length,
            padding=False, return_tensors=None,
        )["input_ids"])

        labels = [-100] * prompt_len + input_ids[prompt_len:]
        labels = labels[: self.max_length]

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
            "skill":          skill,
            "true_label":     int(row[LABEL_COL[skill]]),
        }
