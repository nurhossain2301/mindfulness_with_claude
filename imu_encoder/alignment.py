"""
Alignment module: projects 100Hz encoder embeddings into LLM token-embedding space.

Inspired by LLaVA: instead of converting sensor features to text, we produce K
"soft tokens" that are prepended to the LLM's text token embeddings.  The LLM
attends to these soft tokens just like real tokens, so no information is lost
through discretisation.

K=4 soft tokens are used:
  token 0 — global session embedding  (from attention aggregator)
  token 1 — early-third mean          (windows  0–31, first ~160 s)
  token 2 — mid-third mean            (windows 32–63, mid   ~160 s)
  token 3 — late-third mean           (windows 64–95, last  ~160 s)

The per-third embeddings let the LLM reason about temporal progression
(warm-up → focus → wind-down) without needing to text-serialise attention weights.

Architecture:
  AlignmentMLP : Linear(enc_dim → hidden) → GELU → Linear(hidden → llm_dim)
  enc_dim = 128  (HierarchicalIMU win_dim)
  llm_dim = 4096 (Llama-3.1-8B hidden_size)
"""

import torch
import torch.nn as nn
from imu_encoder.model_100hz import N_WIN


N_SOFT_TOKENS = 4    # global + early + mid + late


class AlignmentMLP(nn.Module):
    """
    Two-layer MLP that projects K encoder embeddings into the LLM embedding space.

    enc_dim : output dimension of HierarchicalIMU (win_dim, typically 128)
    llm_dim : LLM hidden size (4096 for Llama-3.1-8B)

    Always runs in float32 for numerical stability.  Caller should cast the
    output to float16 only after concatenating with LLM embeddings.
    The final linear layer is zero-initialised so soft tokens start as near-zero
    vectors that the LLM can safely ignore at the beginning of training.
    """
    def __init__(self, enc_dim: int = 128, llm_dim: int = 4096):
        super().__init__()
        hidden = llm_dim // 2   # 2048
        self.proj = nn.Sequential(
            nn.Linear(enc_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, llm_dim),
        )
        # Small non-zero init → soft tokens are tiny but non-degenerate from step 1.
        # Pure zero-init caused bfloat16 FFN backward NaN (inf×0=NaN from degenerate attention).
        nn.init.normal_(self.proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, K, enc_dim)
        returns (B, K, llm_dim)
        """
        return self.proj(x)


@torch.no_grad()
def extract_segment_embeddings(imu_model, x_raw: torch.Tensor,
                                pre: torch.Tensor,
                                mask: torch.Tensor) -> torch.Tensor:
    """
    Extract K=4 segment embeddings from a frozen HierarchicalIMU encoder.

    Steps:
      1. Encode all N_WIN windows → (B, N_WIN, win_dim)
      2. Pool into 4 segments: global (attention), early, mid, late thirds
      3. Return (B, 4, win_dim)

    The caller is responsible for moving `imu_model` to the correct device.
    x_raw, pre, mask must be on the same device as imu_model.
    """
    B = x_raw.size(0)
    n3 = N_WIN // 3   # 32 windows per third

    # Window encoding: (B*N_WIN, 6, W) → (B, N_WIN, win_dim)
    x_win = x_raw.reshape(B * N_WIN, 6, imu_model.w)
    emb   = imu_model.window_enc(x_win).reshape(B, N_WIN, -1)  # (B, 96, win_dim)

    # Global: use the trained attention aggregator
    global_emb = imu_model.aggregator(emb, mask)                # (B, win_dim)

    # Temporal thirds: simple mean pooling over windows
    # Apply mask so padding windows don't contribute
    if mask is not None:
        mask_f = mask.float().unsqueeze(-1)                     # (B, 96, 1)
        emb_m  = emb * mask_f
    else:
        emb_m = emb

    early = emb_m[:, :n3,     :].sum(dim=1) / mask_f[:, :n3,     :].sum(dim=1).clamp(min=1)
    mid   = emb_m[:, n3:2*n3, :].sum(dim=1) / mask_f[:, n3:2*n3, :].sum(dim=1).clamp(min=1)
    late  = emb_m[:, 2*n3:,   :].sum(dim=1) / mask_f[:, 2*n3:,   :].sum(dim=1).clamp(min=1)

    # Stack → (B, 4, win_dim)
    return torch.stack([global_emb, early, mid, late], dim=1)
