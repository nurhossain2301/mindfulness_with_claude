"""
PyTorch Dataset that joins sensor_cache_steps512.npz features with
user_session_split.csv labels and produces tokenized LLM examples.

Each (session, skill) pair becomes one training example — 3x the signal
compared to predicting all skills jointly, and avoids multi-label collapse.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .feature_to_text import build_prompt, build_answer, build_cascaded_prompt, parse_answer_single

SKILLS = ["concentration", "clarity", "equanimity"]
LABEL_COL = {s: f"{s}_label" for s in SKILLS}
LABEL_NAME_COL = {s: f"{s}_label_name" for s in SKILLS}


def make_ordinal_soft(alpha: float) -> np.ndarray:
    """Adjacent-class soft label matrix.
    alpha=0.2 → low=[0.8,0.2,0.0], medium=[0.1,0.8,0.1], high=[0.0,0.2,0.8]
    alpha=0.1 → gentler smoothing (Option C)
    alpha=0.0 → one-hot (no smoothing)
    """
    return np.array([
        [1 - alpha,     alpha,         0.0        ],
        [alpha / 2,     1 - alpha,     alpha / 2  ],
        [0.0,           alpha,         1 - alpha  ],
    ], dtype=np.float32)

SYSTEM_MSG = (
    "You are an expert in mindfulness research analyzing wearable IMU "
    "sensor data to predict meditation session quality. "
    "Use the statistical features of body movement and rotation to "
    "infer the participant's post-session mental state."
)


class MindfulnessLLMDataset(Dataset):
    """
    One example per (session × skill). train split: 786×3=2358 examples.
    """
    def __init__(self, features: np.ndarray, feature_names: list, df: pd.DataFrame,
                 tokenizer, split: str, max_length: int = 768, cascaded: bool = False,
                 single_skill: str = None, soft_alpha: float = 0.2):
        assert split in ("train", "val", "test")
        if single_skill is not None:
            assert single_skill in SKILLS, f"single_skill must be one of {SKILLS}"
        mask = df["split"] == split
        self.df = df[mask].reset_index(drop=True)
        self.features = features[mask.values]
        self.feature_names = list(feature_names)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        self.cascaded = cascaded
        self._soft_matrix = make_ordinal_soft(soft_alpha)

        # Expand: one entry per (session_idx, skill)
        self.index = [
            (sess_idx, skill)
            for sess_idx in range(len(self.df))
            for skill in (SKILLS if single_skill is None else [single_skill])
        ]

    def __len__(self):
        return len(self.index)

    @property
    def flat_labels(self) -> list:
        """One integer label (0/1/2) per example, in index order. Used for WeightedRandomSampler."""
        return [
            int(self.df.iloc[sess_idx][LABEL_COL[skill]])
            for sess_idx, skill in self.index
        ]

    @property
    def concentration_labels(self) -> list:
        """Concentration label per example (by session). Used for session-level balanced sampler."""
        return [
            int(self.df.iloc[sess_idx][LABEL_COL["concentration"]])
            for sess_idx, _ in self.index
        ]

    def __getitem__(self, idx):
        sess_idx, skill = self.index[idx]
        row = self.df.iloc[sess_idx]
        feat_dict = dict(zip(self.feature_names, self.features[sess_idx].tolist()))

        if self.cascaded and skill == "concentration":
            prompt = build_cascaded_prompt(
                feat_dict,
                clarity_label=row[LABEL_NAME_COL["clarity"]],
                equanimity_label=row[LABEL_NAME_COL["equanimity"]],
            )
        else:
            prompt = build_prompt(feat_dict, skill)
        answer = build_answer(row[LABEL_NAME_COL[skill]])

        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt},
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

        # Mask loss on prompt; only compute it on the answer word + eos
        prompt_text = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        prompt_len = len(self.tokenizer(
            prompt_text, truncation=True, max_length=self.max_length,
            padding=False, return_tensors=None,
        )["input_ids"])

        labels = [-100] * prompt_len + input_ids[prompt_len:]
        labels = labels[: self.max_length]

        true_lbl = int(row[LABEL_COL[skill]])
        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
            "skill":          skill,
            "true_label":     true_lbl,
            "soft_label":     torch.tensor(self._soft_matrix[true_lbl], dtype=torch.float),
        }


def collate_fn(batch, pad_token_id: int):
    max_len = max(b["input_ids"].size(0) for b in batch)

    input_ids_list, attn_list, labels_list = [], [], []
    for b in batch:
        pad_len = max_len - b["input_ids"].size(0)
        input_ids_list.append(
            torch.cat([b["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        )
        attn_list.append(
            torch.cat([b["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )
        labels_list.append(
            torch.cat([b["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )

    return {
        "input_ids":      torch.stack(input_ids_list),
        "attention_mask": torch.stack(attn_list),
        "labels":         torch.stack(labels_list),
        "skill":          [b["skill"] for b in batch],
        "true_label":     torch.tensor([b["true_label"] for b in batch]),
        "soft_label":     torch.stack([b["soft_label"] for b in batch]),
    }


def load_data(npz_path: str, csv_path: str):
    data = np.load(npz_path, allow_pickle=True)
    features = data["features"].copy().astype(np.float32)
    feature_names = list(data["feature_names"])
    df = pd.read_csv(csv_path)
    assert len(df) == len(features), "CSV and NPZ row counts must match"

    # Impute NaN with train-only median to avoid leaking val/test distribution
    nan_mask = np.isnan(features)
    if nan_mask.any():
        train_mask = df["split"].values == "train"
        col_medians = np.nanmedian(features[train_mask], axis=0)
        idxs = np.where(nan_mask)
        features[idxs] = col_medians[idxs[1]]

    return features, feature_names, df
