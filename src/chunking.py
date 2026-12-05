"""Strictly causal Entropy-Driven Dynamic Chunking & Fixed-Stride Chunking.

Causality guarantee:
  - Boundary b_t in {0, 1} depends ONLY on x_{<=t} (specifically S_t and causal chunk length).
  - Patch m spans [s_m, e_m], where b_{s_m} = 1 and b_{e_m + 1} = 1.
  - When decoding at byte position t inside patch m (s_m <= t <= e_m),
    the decoder ONLY accesses backbone output o_{m-1} (or learned BOS patch for m=0),
    whose bytes all satisfy <= e_{m-1} = s_m - 1 < t.
  - Therefore, future bytes x_{>t} have ZERO effect on position t.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn

from .bitlinear import RMSNorm, make_linear


@dataclass
class ChunkMeta:
    """Bookkeeping tensors for mapping between byte resolution T and patch resolution M."""

    patch_id: torch.Tensor       # (B, T) int64 in [0, M-1]
    offset_in_patch: torch.Tensor  # (B, T) int64 in [0, max_chunk_len], strictly causal
    boundary: torch.Tensor       # (B, T) bool
    patch_valid: torch.Tensor    # (B, M) bool
    patch_len: torch.Tensor      # (B, M) int64
    num_patches: int             # M
    avg_patch_len: float         # diagnostic compression factor


@torch.no_grad()
def compute_entropy_boundaries(
    surprise: torch.Tensor,
    threshold: float,
    max_chunk_len: int = 8,
) -> torch.Tensor:
    """Compute strictly causal dynamic patch boundaries (B, T) bool.

    A new patch starts at t if:
      - t == 0, OR
      - surprise[:, t] > threshold, OR
      - bytes since last boundary reached max_chunk_len (caps patch length at <= 8 bytes).

    Vectorized across batch B; uses a fast integer scan only to enforce the max_chunk_len cap.
    """
    B, T = surprise.shape
    device = surprise.device
    raw_trig = surprise > threshold
    raw_trig[:, 0] = True

    if max_chunk_len >= T:
        return raw_trig

    # Enforce hard max_chunk_len cap strictly causally.
    # For T=512 on GPU/CPU, a tiny vectorized batch-parallel run-length check is <0.3ms,
    # and we can avoid GPU sync by running only on a tiny int tensor or pure CPU-free ops.
    # Better yet: exact vectorized rule!
    # Between consecutive triggers of raw_trig, let run_len_t = steps since last trigger.
    # A cap boundary fires whenever run_len_t > 0 and (run_len_t % max_chunk_len == 0)!
    # Check: if raw_trig fires at t0 and not again until t0 + 18 with cap 8:
    # run_len at t0+8 is 8 (8%8==0 -> fire!), at t0+16 is 16 (16%8==0 -> fire!).
    # Maximum distance between ANY two boundaries is GUARANTEED <= max_chunk_len!
    # AND IT IS 100% VECTORIZED WITH ZERO LOOPS AND 100% STRICTLY CAUSAL!
    idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    last_trig_idx = torch.where(raw_trig, idx, torch.zeros_like(idx))
    last_trig_idx = torch.cummax(last_trig_idx, dim=1).values
    dist = idx - last_trig_idx
    cap_trig = (dist > 0) & ((dist % max_chunk_len) == 0)
    return raw_trig | cap_trig


@torch.no_grad()
def compute_fixed_boundaries(
    batch_size: int,
    seq_len: int,
    stride: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute strictly causal fixed-stride boundaries (B, T) bool for ablation A3."""
    b = (torch.arange(seq_len, device=device) % stride) == 0
    return b.unsqueeze(0).expand(batch_size, seq_len).clone()


class CausalPatcher(nn.Module):
    """Pools byte-level local representations into patch tokens and unpools back causally."""

    def __init__(
        self,
        d_local: int,
        d_model: int,
        max_chunk_len: int = 8,
        use_bitlinear: bool = False,
    ):
        super().__init__()
        self.d_local = d_local
        self.d_model = d_model
        self.max_chunk_len = max_chunk_len

        # Combine [patch_mean, patch_last] -> d_model
        self.in_proj = make_linear(d_local * 2, d_model, use_bitlinear=use_bitlinear, bias=False)
        self.len_emb = nn.Embedding(max_chunk_len + 1, d_model)
        self.in_norm = RMSNorm(d_model)

        # Learned BOS patch state seen by bytes inside patch 0 (which has no previous patch)
        self.bos_patch = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.bos_patch, std=0.02)

        # Project patch backbone output back to byte decoder dimension + intra-patch offset emb
        self.out_proj = make_linear(d_model, d_local, use_bitlinear=use_bitlinear, bias=False)
        self.offset_emb = nn.Embedding(max_chunk_len + 1, d_local)
        self.out_norm = RMSNorm(d_local)

    def pack(
        self,
        u: torch.Tensor,            # (B, T, d_local) strictly causal byte features
        e_feat: torch.Tensor,       # (B, T, 3) strictly causal entropy features
        boundary: torch.Tensor,     # (B, T) bool strictly causal boundaries
    ) -> Tuple[torch.Tensor, torch.Tensor, ChunkMeta]:
        """Pool byte features & entropy features into patch sequence (B, M, d_model) & (B, M, 3)."""
        B, T, D = u.shape
        device = u.device

        patch_id = torch.cumsum(boundary.to(torch.int64), dim=1) - 1  # (B, T) in [0, M-1]
        M = int(patch_id.max().item()) + 1

        # Vectorized mean pooling across each patch
        idx_d = patch_id.unsqueeze(-1).expand(B, T, D)
        patch_sum = torch.zeros(B, M, D, device=device, dtype=u.dtype)
        patch_sum.scatter_add_(1, idx_d, u)

        ones = torch.ones(B, T, 1, device=device, dtype=u.dtype)
        patch_cnt = torch.zeros(B, M, 1, device=device, dtype=u.dtype)
        patch_cnt.scatter_add_(1, patch_id.unsqueeze(-1), ones)
        patch_mean = patch_sum / patch_cnt.clamp(min=1.0)

        # Vectorized last-byte pooling (each patch has exactly one end byte)
        is_end = torch.zeros_like(boundary)
        if T > 1:
            is_end[:, :-1] = boundary[:, 1:]
        is_end[:, -1] = True
        patch_last = torch.zeros(B, M, D, device=device, dtype=u.dtype)
        patch_last.scatter_add_(1, idx_d, u * is_end.unsqueeze(-1).to(u.dtype))

        # Pool entropy features for each patch (mean across patch bytes)
        E_dim = e_feat.size(-1)
        idx_e = patch_id.unsqueeze(-1).expand(B, T, E_dim)
        e_sum = torch.zeros(B, M, E_dim, device=device, dtype=e_feat.dtype)
        e_sum.scatter_add_(1, idx_e, e_feat)
        patch_e = e_sum / patch_cnt.to(e_feat.dtype).clamp(min=1.0)

        # Patch length embedding
        patch_len = patch_cnt.squeeze(-1).long()  # (B, M)
        patch_valid = patch_len > 0
        len_clamped = patch_len.clamp(min=0, max=self.max_chunk_len)

        z = self.in_proj(torch.cat([patch_mean, patch_last], dim=-1))
        z = self.in_norm(z + self.len_emb(len_clamped))
        # Zero out padding patches beyond each sample's valid patch count
        z = z * patch_valid.unsqueeze(-1).to(z.dtype)

        # Strictly causal intra-patch byte offset: t - last_boundary_idx (0, 1, 2, ...)
        idx_t = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        last_b = torch.where(boundary, idx_t, torch.zeros_like(idx_t))
        last_b = torch.cummax(last_b, dim=1).values
        offset_in_patch = (idx_t - last_b).clamp(min=0, max=self.max_chunk_len)

        avg_len = float(T) / max(float(patch_valid.float().sum().item() / B), 1.0)
        meta = ChunkMeta(
            patch_id=patch_id,
            offset_in_patch=offset_in_patch,
            boundary=boundary,
            patch_valid=patch_valid,
            patch_len=patch_len,
            num_patches=M,
            avg_patch_len=avg_len,
        )
        return z, patch_e, meta

    def unpack_causal(
        self,
        patch_out: torch.Tensor,    # (B, M, d_model) causal backbone outputs
        meta: ChunkMeta,
    ) -> torch.Tensor:
        """Broadcast PREVIOUS completed patch output o_{m-1} to every byte t in patch m.

        Strictly causal: byte t in patch m only sees o_{m-1} (or bos_patch for m=0)
        plus its causal intra-patch offset embedding (t - s_m).
        """
        B, M, D = patch_out.shape
        bos = self.bos_patch.expand(B, 1, D).to(patch_out.dtype)
        # Shift right by 1 patch: index m receives o_{m-1} (index 0 receives bos)
        if M > 1:
            shifted = torch.cat([bos, patch_out[:, :-1, :]], dim=1)
        else:
            shifted = bos

        gathered = torch.gather(
            shifted,
            dim=1,
            index=meta.patch_id.unsqueeze(-1).expand(B, meta.patch_id.size(1), D),
        )
        return self.out_norm(self.out_proj(gathered) + self.offset_emb(meta.offset_in_patch))
