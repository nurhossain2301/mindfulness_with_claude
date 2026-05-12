"""
Hierarchical IMU encoder for full-resolution 100Hz session data.

Problem the hierarchy solves: a session is ~48,000 steps (500s × 100Hz),
too long for a single sequence model. We split into N_WIN non-overlapping
windows of W steps each, encode every window with a shared lightweight CNN,
then aggregate with learned attention over the window sequence.

Architecture:
  1. Split  (B, 6, N_WIN*W) → (B*N_WIN, 6, W)
  2. Encode (B*N_WIN, 6, W) → (B*N_WIN, D=128)   shared WindowEncoder
  3. Reshape                 → (B, N_WIN, D)
  4. AttnPool                → (B, D)              learnable soft attention
  5. Fuse + pre-scores       → (B, D)
  6. Heads  3 × Linear(D, 3)

WindowEncoder:
  Conv(6→32, k=15, s=3) → BN → GELU      T: 500→167
  Conv(32→64, k=7, s=3) → BN → GELU      T: 167→56
  Conv(64→D, k=5, s=2)  → BN → GELU      T: 56→28
  AdaptiveAvgPool1d(1)                    → (D,)

Total params: ~400K
"""

from typing import Optional

import torch
import torch.nn as nn


N_WIN = 96    # windows per session
W     = 500   # steps per window  (5 s at 100 Hz)


class WindowEncoder(nn.Module):
    """
    Encode a single 5-second IMU window (6 channels, 500 steps) → D-dim vector.
    Designed to be fast: called N_WIN times per session in a batched forward pass.
    """
    def __init__(self, in_ch: int = 6, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=15, stride=3, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=3, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, out_dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # (B, out_dim)


class AttentionAggregator(nn.Module):
    """
    Soft attention pooling over N_WIN window embeddings.
    Learns which windows are most informative for the session-level label.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, windows: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        windows : (B, N_WIN, D)
        mask    : (B, N_WIN) bool — True for valid windows, False for padding
        returns : (B, D)
        """
        scores = self.score(windows)          # (B, N_WIN, 1)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        weights = torch.softmax(scores, dim=1)  # (B, N_WIN, 1)
        return (weights * windows).sum(dim=1)   # (B, D)


class HierarchicalIMU(nn.Module):
    """
    Full hierarchical encoder: window CNN + attention aggregation + skill heads.

    Inputs:
      x_raw  (B, 6, N_WIN*W)  — full 100Hz session, channels=[ax,ay,az,gx,gy,gz]
      pre    (B, 3)            — pre-session [concentration, clarity, equanimity]
      mask   (B, N_WIN) bool   — True = valid window (optional, for padded sessions)
    Output:
      dict  {'concentration': (B,3), 'clarity': (B,3), 'equanimity': (B,3)}
    """
    SKILLS = ["concentration", "clarity", "equanimity"]

    def __init__(self, win_dim: int = 128, n_win: int = N_WIN, w: int = W,
                 dropout: float = 0.3, pooling: str = "attention"):
        """
        pooling:
          "attention" — learned soft-attention over windows (default; more expressive,
                        risks overfitting with few sessions)
          "meanmax"   — concatenate mean- and max-pooled window embeddings, then project;
                        parameter-free, harder to overfit, better when data is scarce
        """
        super().__init__()
        assert pooling in ("attention", "meanmax")
        self.n_win   = n_win
        self.w       = w
        self.pooling = pooling

        self.window_enc = WindowEncoder(in_ch=6, out_dim=win_dim)

        if pooling == "attention":
            self.aggregator = AttentionAggregator(win_dim)
            agg_out = win_dim
        else:  # meanmax: concat mean + max → project down
            self.agg_proj = nn.Sequential(
                nn.Linear(win_dim * 2, win_dim),
                nn.GELU(),
            )
            agg_out = win_dim

        self.fusion = nn.Sequential(
            nn.Linear(agg_out + 3, win_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleDict({
            s: nn.Linear(win_dim, 3) for s in self.SKILLS
        })

    def forward(self, x_raw: torch.Tensor, pre: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> dict:
        B = x_raw.size(0)

        x_win = x_raw.reshape(B * self.n_win, 6, self.w)   # (B*N_WIN, 6, W)
        emb   = self.window_enc(x_win)                      # (B*N_WIN, D)
        emb   = emb.reshape(B, self.n_win, -1)              # (B, N_WIN, D)

        if self.pooling == "attention":
            session = self.aggregator(emb, mask)             # (B, D)
        else:
            if mask is not None:
                emb = emb * mask.unsqueeze(-1).float()
            session = self.agg_proj(
                torch.cat([emb.mean(dim=1), emb.max(dim=1).values], dim=-1)
            )                                                # (B, D)

        fused = self.fusion(torch.cat([session, pre], dim=-1))
        return {s: self.heads[s](fused) for s in self.SKILLS}
