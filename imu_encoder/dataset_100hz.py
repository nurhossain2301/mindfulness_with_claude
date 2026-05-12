"""
Dataset for the hierarchical 100Hz IMU encoder.
Loads the pre-built session-level cache (artifacts/imu_session_100hz.npz).
"""

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from imu_encoder.dataset import make_ordinal_soft, SKILLS, PRE_COLS
from imu_encoder.model_100hz import N_WIN, W

LABEL_COLS = ["concentration_label", "clarity_label", "equanimity_label"]
TOTAL_STEPS = N_WIN * W   # 48000

POST_SCORE_COLS = ["post_concentration_score", "post_clarity_score", "post_equanimity_score"]


def composite_label_from_scores(df: pd.DataFrame) -> np.ndarray:
    """
    Composite skill = sum of the three post-session scores (each 1-5, range 3-15).
    Bucketing: 0-9 → low (0), 10-13 → medium (1), 14-15 → high (2).
    """
    s = df[POST_SCORE_COLS].sum(axis=1).values
    lbl = np.full(len(s), 1, dtype=np.int64)
    lbl[s <= 9]  = 0
    lbl[s >= 14] = 2
    return lbl


def load_100hz_data(npz_path: str, csv_path: str,
                    engineered_npz: Optional[str] = None):
    """
    Returns x (N, 6, N_WIN*W) float32, pre (N, P) float32, df (N rows).

    If `engineered_npz` is given, loads the K engineered features stored there
    (shape (N, K)), z-scores them with train-split stats, and concatenates them
    onto the right of `pre` so the final pre tensor has shape (N, 3 + K).
    Downstream models read `pre` as a single dense auxiliary vector — no
    further changes needed beyond accepting a larger input dim.

    Normalisation uses train-split stats only.
    """
    data = np.load(npz_path, allow_pickle=True)
    x    = data["x"].astype(np.float32)   # (N, 6, 48000)
    df   = pd.read_csv(csv_path)
    assert len(df) == len(x)

    train_mask = df["split"].values == "train"

    # Per-channel z-score using train set mean/std over all time steps
    x_mean = x[train_mask].mean(axis=(0, 2), keepdims=True)   # (1, 6, 1)
    x_std  = x[train_mask].std(axis=(0, 2), keepdims=True) + 1e-6
    x      = (x - x_mean) / x_std

    # Pre-session scores
    pre = df[PRE_COLS].replace("-", np.nan).values.astype(np.float32)
    col_med = np.nanmedian(pre[train_mask], axis=0)
    nan_idx = np.where(np.isnan(pre))
    pre[nan_idx] = col_med[nan_idx[1]]
    pre_mean = pre[train_mask].mean(axis=0, keepdims=True)
    pre_std  = pre[train_mask].std(axis=0, keepdims=True) + 1e-6
    pre      = (pre - pre_mean) / pre_std

    if engineered_npz is not None:
        ef = np.load(engineered_npz, allow_pickle=True)
        eng = ef["features"].astype(np.float32)                 # (N, K)
        assert len(eng) == len(x), \
            f"engineered features row count {len(eng)} != session count {len(x)}"
        eng_mean = eng[train_mask].mean(axis=0, keepdims=True)
        eng_std  = eng[train_mask].std(axis=0, keepdims=True) + 1e-6
        eng      = (eng - eng_mean) / eng_std
        pre      = np.concatenate([pre, eng], axis=1).astype(np.float32)
        print(f"Loaded {eng.shape[1]} engineered features → pre dim = {pre.shape[1]}")

    return x, pre, df


class IMU100HzDataset(Dataset):
    """
    One session = one example.  Returns:
      x_raw  (6, N_WIN*W)   — normalised 100Hz session
      pre    (3,)            — normalised pre-session scores
      mask   (N_WIN,) bool   — True for valid windows (False = randomly masked during augmentation)
      labels {skill: int}
      soft   {skill: (3,)}

    Augmentation (train only):
      noise_std   — add Gaussian noise to each time step
      mask_rate   — randomly zero out this fraction of windows (model learns to ignore absent windows)
    """
    def __init__(self, x: np.ndarray, pre: np.ndarray, df: pd.DataFrame,
                 split: str, soft_alpha: float = 0.2,
                 augment: bool = False, noise_std: float = 0.05,
                 mask_rate: float = 0.15, n_win: int = N_WIN,
                 extra_skills: tuple = ()):
        assert split in ("train", "val", "test")
        mask       = df["split"].values == split
        self.x     = x[mask]
        self.pre   = pre[mask]
        self.df    = df[mask].reset_index(drop=True)
        self.soft  = make_ordinal_soft(soft_alpha)
        self.n_win = n_win
        self.augment   = augment
        self.noise_std = noise_std
        self.mask_rate = mask_rate
        self.skills = list(SKILLS) + list(extra_skills)
        if "composite" in extra_skills:
            self.df["composite_label"] = composite_label_from_scores(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row   = self.df.iloc[idx]
        x_raw = torch.from_numpy(self.x[idx].copy())   # (6, 48000)
        pre   = torch.from_numpy(self.pre[idx])         # (3,)
        win_mask = torch.ones(self.n_win, dtype=torch.bool)

        if self.augment:
            # Additive Gaussian noise
            if self.noise_std > 0:
                x_raw = x_raw + torch.randn_like(x_raw) * self.noise_std
            # Random window masking: zero out windows and mark invalid
            if self.mask_rate > 0:
                drop = torch.rand(self.n_win) < self.mask_rate
                # Keep at least half valid to preserve supervision signal
                if drop.sum() < self.n_win // 2:
                    win_mask[drop] = False
                    w = x_raw.shape[1] // self.n_win
                    for i in range(self.n_win):
                        if drop[i]:
                            x_raw[:, i * w : (i + 1) * w] = 0.0

        labels = {s: int(row[f"{s}_label"]) for s in self.skills}
        soft   = {s: torch.tensor(self.soft[labels[s]], dtype=torch.float)
                  for s in self.skills}
        return {"x_raw": x_raw, "pre": pre, "mask": win_mask,
                "labels": labels, "soft": soft}
