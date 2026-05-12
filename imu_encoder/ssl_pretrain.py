"""
Self-supervised pre-training for the multi-scale 100 Hz IMU encoder.

Objective: masked window modelling (BERT-style on time-series).
For each scale (small / mid / large) we:
  1. Encode every window with the scale's conv stem  -> (B, n_win, D) token sequence
  2. Detach a copy as target                           -> (B, n_win, D)  stop-grad
  3. Randomly mask 15% of token positions and replace with a learnable [MASK]
  4. Add a learned positional embedding
  5. Run a small Transformer over the masked sequence
  6. MSE between Transformer output (via linear predictor) and target at masked positions

Joint pretraining: the three per-scale losses are summed in a single forward pass.
After pretraining we extract the three window-encoder state_dicts and load them
into the matching branches of `MultiScaleHierarchicalIMU` for downstream fine-tuning.

Why this objective:
  - Operates at window-token resolution, the same granularity the downstream attention
    aggregator works on. The conv stem learns representations that are predictable from
    surrounding context  ==  representations that capture session-level temporal structure.
  - Uses only the *train* split sessions (no labels touched anywhere) — no test/val leakage.
  - Per FINDINGS.md, this is the priority lever after Exps 22-25 confirmed architecture
    changes alone are exhausted on 786 labelled sessions.
"""

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from imu_encoder.model_multiscale import (
    CONV_SPECS_SMALL,
    CONV_SPECS_MID,
    CONV_SPECS_LARGE,
    _make_window_encoder,
)


SCALE_CONFIG = {
    "small": {"n_win": 192, "w": 250,  "dim": 128, "conv": CONV_SPECS_SMALL},
    "mid":   {"n_win":  96, "w": 500,  "dim": 128, "conv": CONV_SPECS_MID},
    "large": {"n_win":  48, "w": 1000, "dim": 256, "conv": CONV_SPECS_LARGE},
}


class SSLHead(nn.Module):
    """
    Transformer + predictor that operates on one scale's window-token sequence.
    The conv stem (the part we want to pretrain) lives outside this module so it
    can be extracted cleanly afterwards.
    """
    def __init__(self, n_win: int, dim: int,
                 n_heads: int = 4, n_layers: int = 2,
                 ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_win = n_win
        self.dim   = dim
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_emb    = nn.Parameter(torch.zeros(1, n_win, dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.predictor   = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_emb,    std=0.02)

    def forward(self, tokens: torch.Tensor, mask_prob: float) -> tuple[torch.Tensor, torch.Tensor]:
        """
        tokens : (B, n_win, dim)  — output of the conv stem (gradients flow back through this)
        Returns (loss, mask_bool) where mask_bool is True at masked positions.
        """
        B, N, D = tokens.shape
        target = tokens.detach()

        mask = torch.rand(B, N, device=tokens.device) < mask_prob   # (B, N) bool
        if not mask.any():
            # Guarantee at least one masked position per batch element to keep
            # the loss well-defined.
            idx = torch.randint(0, N, (B,), device=tokens.device)
            mask[torch.arange(B, device=tokens.device), idx] = True

        mask_tok = self.mask_token.expand(B, N, D)
        masked_in = torch.where(mask.unsqueeze(-1), mask_tok, tokens)
        masked_in = masked_in + self.pos_emb

        h = self.transformer(masked_in)
        pred = self.predictor(h)
        loss = F.mse_loss(pred[mask], target[mask])
        return loss, mask


class MultiScaleSSL(nn.Module):
    """
    Holds the three scale-specific conv window encoders and their SSL heads.
    """
    def __init__(self, mask_prob: float = 0.15,
                 n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.mask_prob = mask_prob

        self.window_enc_small = _make_window_encoder(CONV_SPECS_SMALL)
        self.window_enc_mid   = _make_window_encoder(CONV_SPECS_MID)
        self.window_enc_large = _make_window_encoder(CONV_SPECS_LARGE)

        self.head_small = SSLHead(n_win=SCALE_CONFIG["small"]["n_win"],
                                  dim=SCALE_CONFIG["small"]["dim"],
                                  n_heads=n_heads, n_layers=n_layers)
        self.head_mid   = SSLHead(n_win=SCALE_CONFIG["mid"]["n_win"],
                                  dim=SCALE_CONFIG["mid"]["dim"],
                                  n_heads=n_heads, n_layers=n_layers)
        self.head_large = SSLHead(n_win=SCALE_CONFIG["large"]["n_win"],
                                  dim=SCALE_CONFIG["large"]["dim"],
                                  n_heads=n_heads, n_layers=n_layers)

    @staticmethod
    def _tokenise(x_raw: torch.Tensor, encoder: nn.Module,
                  n_win: int, w: int, dim: int) -> torch.Tensor:
        B = x_raw.size(0)
        x_win  = x_raw.reshape(B * n_win, 6, w)
        tokens = encoder(x_win).squeeze(-1).reshape(B, n_win, dim)
        return tokens

    def forward(self, x_raw: torch.Tensor) -> dict:
        cfg_s, cfg_m, cfg_l = SCALE_CONFIG["small"], SCALE_CONFIG["mid"], SCALE_CONFIG["large"]
        toks_s = self._tokenise(x_raw, self.window_enc_small, **{k: cfg_s[k] for k in ("n_win", "w", "dim")})
        toks_m = self._tokenise(x_raw, self.window_enc_mid,   **{k: cfg_m[k] for k in ("n_win", "w", "dim")})
        toks_l = self._tokenise(x_raw, self.window_enc_large, **{k: cfg_l[k] for k in ("n_win", "w", "dim")})

        loss_s, _ = self.head_small(toks_s, self.mask_prob)
        loss_m, _ = self.head_mid(  toks_m, self.mask_prob)
        loss_l, _ = self.head_large(toks_l, self.mask_prob)

        return {
            "loss":       loss_s + loss_m + loss_l,
            "loss_small": loss_s.detach(),
            "loss_mid":   loss_m.detach(),
            "loss_large": loss_l.detach(),
        }

    def encoder_state_dicts(self) -> dict:
        """Return only the conv-stem weights — what the downstream model needs."""
        return {
            "small": self.window_enc_small.state_dict(),
            "mid":   self.window_enc_mid.state_dict(),
            "large": self.window_enc_large.state_dict(),
        }


class IMU100HzSSLDataset(Dataset):
    """
    Minimal dataset for SSL: returns only the normalised raw session signal.
    No labels are touched.
    """
    def __init__(self, x: np.ndarray, df: pd.DataFrame, splits=("train",)):
        mask = df["split"].isin(splits).values
        self.x = x[mask]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.x[idx].copy())   # (6, 48000)


def load_pretrained_into_multiscale(model, ckpt_path: str,
                                    strict: bool = True,
                                    map_location: str = "cpu") -> dict:
    """
    Load SSL-pretrained window encoder weights into a `MultiScaleHierarchicalIMU`.

    The SSL checkpoint is a dict containing `"encoders"` keyed by `small`/`mid`/`large`.
    Each entry is the state_dict of the corresponding `_make_window_encoder` Sequential.
    The downstream multi-scale model stores the same Sequentials at
    `model.{branch}.window_enc`, so we can load them directly.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location)
    encoders = ckpt["encoders"] if "encoders" in ckpt else ckpt
    report = {}
    for branch_name, branch_mod in [("small", model.small),
                                    ("mid",   model.mid),
                                    ("large", model.large)]:
        if branch_name not in encoders:
            report[branch_name] = "missing"
            if strict:
                raise KeyError(f"SSL ckpt missing encoder for branch '{branch_name}'")
            continue
        missing, unexpected = branch_mod.window_enc.load_state_dict(
            encoders[branch_name], strict=strict,
        )
        report[branch_name] = {
            "loaded": True,
            "missing_keys":   list(missing) if missing else [],
            "unexpected_keys": list(unexpected) if unexpected else [],
        }
    return report
