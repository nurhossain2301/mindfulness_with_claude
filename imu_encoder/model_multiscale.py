"""
Multi-scale hierarchical IMU encoder.

Three parallel branches process the same 100 Hz session at different temporal
receptive fields, addressing the win_dim trade-off observed in single-scale
configs (256 helps clarity, hurts equanimity; 128 is the inverse).

  Small (2.5 s)  : 192 windows × 250 steps  → 128-dim,  attention pool
  Mid   (5.0 s)  :  96 windows × 500 steps  → 128-dim,  attention pool
  Large (10  s)  :  48 windows × 1000 steps → 256-dim,  attention pool

Total session length: 48 000 steps (= 192·250 = 96·500 = 48·1000).
"""

from typing import Optional

import torch
import torch.nn as nn

from imu_encoder.model_100hz import AttentionAggregator


N_WIN_MID = 96
W_MID     = 500
SESSION_STEPS = N_WIN_MID * W_MID   # 48 000


def _make_window_encoder(conv_specs, in_ch: int = 6) -> nn.Sequential:
    layers, cur = [], in_ch
    for out_ch, k, s, p in conv_specs:
        layers += [
            nn.Conv1d(cur, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        ]
        cur = out_ch
    layers += [nn.AdaptiveAvgPool1d(1)]
    return nn.Sequential(*layers)


CONV_SPECS_SMALL = [(32, 11, 2, 5), (64, 7, 2, 3), (128, 5, 2, 2)]
CONV_SPECS_MID   = [(32, 15, 3, 7), (64, 7, 3, 3), (128, 5, 2, 2)]
CONV_SPECS_LARGE = [(32, 21, 3, 10), (64, 9, 3, 4), (128, 5, 2, 2), (256, 3, 2, 1)]
CONV_SPECS_SPEC  = [(32, 11, 2, 5), (64, 7, 2, 3), (128, 5, 2, 2)]


class ScaleBranch(nn.Module):
    def __init__(self, n_win: int, w: int, win_dim: int, conv_specs):
        super().__init__()
        assert conv_specs[-1][0] == win_dim, "last conv channel must equal win_dim"
        self.n_win   = n_win
        self.w       = w
        self.win_dim = win_dim
        self.window_enc = _make_window_encoder(conv_specs)
        self.aggregator = AttentionAggregator(win_dim)

    def forward(self, x_raw: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x_raw.size(0)
        x_win = x_raw.reshape(B * self.n_win, 6, self.w)
        emb   = self.window_enc(x_win).squeeze(-1).reshape(B, self.n_win, self.win_dim)
        return self.aggregator(emb, mask)


class SpectralBranch(nn.Module):
    """
    Per-window FFT magnitude branch. Frequency-domain features are largely
    orthogonal to time-domain conv features and target the clarity↔equanimity
    trade-off directly: low-freq power maps to postural stability, high-freq
    energy to micro-movement.
    """
    def __init__(self, n_win: int = 96, w: int = 500, win_dim: int = 128):
        super().__init__()
        self.n_win   = n_win
        self.w       = w
        self.win_dim = win_dim
        self.spec_encoder = _make_window_encoder(CONV_SPECS_SPEC, in_ch=6)
        self.aggregator   = AttentionAggregator(win_dim)

    def forward(self, x_raw: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x_raw.size(0)
        x_win = x_raw.reshape(B * self.n_win, 6, self.w)
        spec  = torch.fft.rfft(x_win, dim=-1).abs()
        spec  = torch.log1p(spec)
        emb   = self.spec_encoder(spec).squeeze(-1).reshape(B, self.n_win, self.win_dim)
        return self.aggregator(emb, mask)


def _derive_masks(mask_mid: Optional[torch.Tensor]):
    if mask_mid is None:
        return None, None, None
    mask_small = mask_mid.repeat_interleave(2, dim=1)            # (B, 192)
    mask_large = mask_mid[:, 0::2] & mask_mid[:, 1::2]           # (B, 48)
    return mask_small, mask_mid, mask_large


SKILL_BRANCH_ROUTING = {
    "concentration": ("small", "mid", "large"),
    "clarity":       ("mid",   "large"),
    "equanimity":    ("mid",),
    "composite":     ("mid",   "large"),
}


class MultiScaleHierarchicalIMU(nn.Module):
    SKILLS = ["concentration", "clarity", "equanimity"]

    def __init__(self,
                 small_dim: int = 128,
                 mid_dim:   int = 128,
                 large_dim: int = 256,
                 spec_dim:  int = 128,
                 fusion_dim: int = 256,
                 dropout: float = 0.3,
                 skills=None,
                 with_fft: bool = False,
                 skill_routing: bool = False,
                 aux_dim: int = 3):
        """
        aux_dim: dimensionality of the auxiliary vector passed alongside the
                 multi-scale features at the fusion layer. Defaults to 3 (just
                 the pre-session scores). When engineered features are loaded,
                 this is 3 + K (K = number of engineered features).
        """
        super().__init__()
        self.skill_names = list(skills) if skills is not None else list(self.SKILLS)
        self.with_fft = with_fft
        self.skill_routing = skill_routing
        self.aux_dim = aux_dim
        self.small = ScaleBranch(n_win=192, w=250,  win_dim=small_dim,
                                 conv_specs=CONV_SPECS_SMALL)
        self.mid   = ScaleBranch(n_win=96,  w=500,  win_dim=mid_dim,
                                 conv_specs=CONV_SPECS_MID)
        self.large = ScaleBranch(n_win=48,  w=1000, win_dim=large_dim,
                                 conv_specs=CONV_SPECS_LARGE)
        if with_fft:
            self.spec = SpectralBranch(n_win=96, w=500, win_dim=spec_dim)
        self._branch_dim = {
            "small": small_dim, "mid": mid_dim, "large": large_dim, "spec": spec_dim,
        }

        if skill_routing:
            self.fusion_per_skill = nn.ModuleDict()
            self.heads = nn.ModuleDict()
            for s in self.skill_names:
                branches = SKILL_BRANCH_ROUTING.get(s, ("small", "mid", "large"))
                in_dim = sum(self._branch_dim[b] for b in branches) + aux_dim
                out_dim = max(128, fusion_dim // 2) if len(branches) == 1 else fusion_dim
                self.fusion_per_skill[s] = nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.heads[s] = nn.Linear(out_dim, 3)
        else:
            fused_in = small_dim + mid_dim + large_dim + (spec_dim if with_fft else 0) + aux_dim
            self.fusion = nn.Sequential(
                nn.Linear(fused_in, fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.heads = nn.ModuleDict({
                s: nn.Linear(fusion_dim, 3) for s in self.skill_names
            })

    def forward(self, x_raw: torch.Tensor, pre: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> dict:
        mask_s, mask_m, mask_l = _derive_masks(mask)
        s = self.small(x_raw, mask_s)
        m = self.mid(x_raw,   mask_m)
        l = self.large(x_raw, mask_l)
        feats = {"small": s, "mid": m, "large": l}
        if self.with_fft:
            feats["spec"] = self.spec(x_raw, mask_m)

        if self.skill_routing:
            out = {}
            for skill in self.skill_names:
                branches = SKILL_BRANCH_ROUTING.get(skill, ("small", "mid", "large"))
                parts = [feats[b] for b in branches] + [pre]
                fused = self.fusion_per_skill[skill](torch.cat(parts, dim=-1))
                out[skill] = self.heads[skill](fused)
            return out

        parts = [s, m, l]
        if self.with_fft:
            parts.append(feats["spec"])
        parts.append(pre)
        fused = self.fusion(torch.cat(parts, dim=-1))
        return {k: head(fused) for k, head in self.heads.items()}

    @torch.no_grad()
    def segment_embeddings(self, x_raw: torch.Tensor,
                           mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Return (B, 4, mid_dim) segment embeddings for the alignment module.

        Uses the mid (5 s) branch — its window grid matches what the existing
        AlignmentMLP expects (96 windows, K=4 thirds).
        """
        B = x_raw.size(0)
        x_win = x_raw.reshape(B * self.mid.n_win, 6, self.mid.w)
        emb   = (self.mid.window_enc(x_win).squeeze(-1)
                 .reshape(B, self.mid.n_win, self.mid.win_dim))

        n3 = self.mid.n_win // 3
        if mask is not None:
            mf = mask.float().unsqueeze(-1)
            emb_m = emb * mf
            denom_early = mf[:, :n3].sum(dim=1).clamp(min=1)
            denom_mid   = mf[:, n3:2*n3].sum(dim=1).clamp(min=1)
            denom_late  = mf[:, 2*n3:].sum(dim=1).clamp(min=1)
        else:
            emb_m, denom_early = emb, n3
            denom_mid, denom_late = n3, self.mid.n_win - 2*n3

        early = emb_m[:, :n3].sum(dim=1)     / denom_early
        midt  = emb_m[:, n3:2*n3].sum(dim=1) / denom_mid
        late  = emb_m[:, 2*n3:].sum(dim=1)   / denom_late
        global_emb = self.mid.aggregator(emb, mask)
        return torch.stack([global_emb, early, midt, late], dim=1)
