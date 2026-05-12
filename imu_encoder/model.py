"""
Dual-branch 1D residual CNN encoder for raw IMU time-series.

Architecture:
  AccelBranch: (B, 3, 512) → (B, 256)   — accelerometer X/Y/Z
  GyroBranch:  (B, 3, 512) → (B, 256)   — gyroscope X/Y/Z
  Fusion:      cat(256, 256) + pre_scores(3) → Linear(515, 256) → GELU → Dropout
  Heads:       3 × Linear(256, 3)  [concentration, clarity, equanimity]
"""

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7,
                 stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size, stride=1,
                      padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                          nn.BatchNorm1d(out_ch))
            if in_ch != out_ch or stride != 1 else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class IMUBranch(nn.Module):
    """
    Encode one 3-axis IMU signal (accel or gyro) into a fixed-size embedding.

    Input:  (B, 3, T=512)
    Output: (B, embed_dim)
    """
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.blocks = nn.Sequential(
            ResBlock1D(3,   64,        kernel_size=7, stride=2),   # → T/2 = 256
            ResBlock1D(64,  128,       kernel_size=7, stride=2),   # → T/4 = 128
            ResBlock1D(128, embed_dim, kernel_size=7, stride=2),   # → T/8 = 64
            ResBlock1D(embed_dim, embed_dim, kernel_size=7, dilation=4),  # wider RF
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.blocks(x)).squeeze(-1)   # (B, embed_dim)


class DualEncoderIMU(nn.Module):
    """
    Dual-branch IMU encoder with multi-task skill classification heads.

    Inputs:
      x_raw  (B, 6, 512)   — channels 0:3 = accel, 3:6 = gyro
      pre    (B, 3)         — pre-session [concentration, clarity, equanimity] scores (0–5)
    Output:
      logits dict {'concentration': (B,3), 'clarity': (B,3), 'equanimity': (B,3)}
    """
    SKILLS = ["concentration", "clarity", "equanimity"]

    def __init__(self, embed_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.accel_enc = IMUBranch(embed_dim)
        self.gyro_enc  = IMUBranch(embed_dim)

        fusion_in = embed_dim * 2 + 3   # accel + gyro + pre-session scores
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleDict({
            s: nn.Linear(embed_dim, 3) for s in self.SKILLS
        })

    def forward(self, x_raw: torch.Tensor,
                pre: torch.Tensor) -> dict[str, torch.Tensor]:
        accel_emb = self.accel_enc(x_raw[:, :3, :])   # (B, 256)
        gyro_emb  = self.gyro_enc(x_raw[:, 3:, :])    # (B, 256)
        fused = self.fusion(torch.cat([accel_emb, gyro_emb, pre], dim=-1))
        return {s: self.heads[s](fused) for s in self.SKILLS}
