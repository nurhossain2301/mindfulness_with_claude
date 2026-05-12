"""
Dataset for raw IMU dual-encoder training.
Loads raw time-series `x` (6, 512) from the NPZ cache instead of
the 74 statistical features used by the LLM pipeline.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SKILLS = ["concentration", "clarity", "equanimity"]
LABEL_COL = {s: f"{s}_label" for s in SKILLS}
PRE_COLS  = ["pre_concentration", "pre_clarity", "pre_equanimity"]


def make_ordinal_soft(alpha: float = 0.2) -> np.ndarray:
    """Same ordinal soft-label matrix as llm_mindfulness.dataset."""
    return np.array([
        [1 - alpha,   alpha,       0.0      ],
        [alpha / 2,   1 - alpha,   alpha / 2],
        [0.0,         alpha,       1 - alpha],
    ], dtype=np.float32)


def load_raw_data(npz_path: str, csv_path: str):
    data = np.load(npz_path, allow_pickle=True)
    x    = data["x"].copy().astype(np.float32)   # (N, 6, 512)
    df   = pd.read_csv(csv_path)
    assert len(df) == len(x)

    # Normalise pre-session scores: replace missing ('-') with train-split median, then z-score
    train_mask = df["split"].values == "train"
    pre = df[PRE_COLS].replace("-", np.nan).values.astype(np.float32)
    col_medians = np.nanmedian(pre[train_mask], axis=0)
    nan_idx = np.where(np.isnan(pre))
    pre[nan_idx] = col_medians[nan_idx[1]]
    pre_mean = pre[train_mask].mean(axis=0, keepdims=True)
    pre_std  = pre[train_mask].std(axis=0, keepdims=True) + 1e-6
    pre      = (pre - pre_mean) / pre_std

    # Per-channel z-score normalisation using train set
    x_mean = x[train_mask].mean(axis=(0, 2), keepdims=True)  # (1, 6, 1)
    x_std  = x[train_mask].std(axis=(0, 2), keepdims=True) + 1e-6
    x      = (x - x_mean) / x_std

    return x, pre, df


class IMURawDataset(Dataset):
    """
    One session = one example (multi-task: all 3 skill labels per session).
    Returns x_raw (6, 512), pre_scores (3,), and labels dict {skill: int}.
    """
    def __init__(self, x: np.ndarray, pre: np.ndarray, df: pd.DataFrame,
                 split: str, soft_alpha: float = 0.2):
        assert split in ("train", "val", "test")
        mask       = df["split"].values == split
        self.x     = x[mask]
        self.pre   = pre[mask]
        self.df    = df[mask].reset_index(drop=True)
        self.soft  = make_ordinal_soft(soft_alpha)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row    = self.df.iloc[idx]
        x_raw  = torch.from_numpy(self.x[idx])        # (6, 512)
        pre    = torch.from_numpy(self.pre[idx])       # (3,)
        labels = {s: int(row[LABEL_COL[s]]) for s in SKILLS}
        soft   = {s: torch.tensor(self.soft[labels[s]], dtype=torch.float)
                  for s in SKILLS}
        return {"x_raw": x_raw, "pre": pre, "labels": labels, "soft": soft}
