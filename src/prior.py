"""GPU-resident multi-order Witten-Bell smoothed byte N-gram statistical prior.

Key properties:
  - Strictly causal: predicting x_{t+1} uses only x_{t-3..t}; surprise S_t uses only x_{<=t}.
  - Zero training leakage: designed for 2-fold Out-of-Fold (OOF) prior estimation on train split.
  - Zero GPU matrix multiplications: O(1)/O(log K) table lookups + precomputed Witten-Bell backoff.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


LN2 = math.log(2.0)


def _top_k_contexts(
    ctx_keys: np.ndarray,
    next_bytes: np.ndarray,
    max_k: int,
    min_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted unique keys (<= max_k) with count >= min_count and their (K, 256) counts."""
    uniq_keys, inv, counts = np.unique(ctx_keys, return_inverse=True, return_counts=True)
    keep = np.flatnonzero(counts >= min_count)
    if len(keep) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 256), dtype=np.int32)
    if len(keep) > max_k:
        keep_counts = counts[keep]
        top_part = np.argpartition(keep_counts, -max_k)[-max_k:]
        keep = keep[top_part]
    # Sort kept keys ascending so torch.searchsorted works directly
    kept_keys = uniq_keys[keep]
    order = np.argsort(kept_keys)
    kept_keys = kept_keys[order].astype(np.int64)
    keep = keep[order]

    # Map original unique index -> rank [0..K-1], -1 if dropped
    remap = np.full(len(uniq_keys), -1, dtype=np.int32)
    remap[keep] = np.arange(len(keep), dtype=np.int32)
    ranks = remap[inv]
    valid = ranks >= 0
    pair_idx = ranks[valid].astype(np.int64) * 256 + next_bytes[valid].astype(np.int64)
    k = len(kept_keys)
    count_mat = np.bincount(pair_idx, minlength=k * 256).reshape(k, 256).astype(np.int32)
    return kept_keys, count_mat


def _witten_bell_blend(
    counts: np.ndarray,
    backoff_probs: np.ndarray,
    gamma: float = 1.0,
) -> np.ndarray:
    """Compute Witten-Bell smoothed probability table.

    counts: (K, 256) int32
    backoff_probs: (K, 256) float32
    """
    n_tot = counts.sum(axis=1, keepdims=True).astype(np.float32)  # (K, 1)
    u_uniq = (counts > 0).sum(axis=1, keepdims=True).astype(np.float32)  # (K, 1)
    lam = n_tot / np.maximum(n_tot + gamma * u_uniq, 1e-6)
    emp = counts.astype(np.float32) / np.maximum(n_tot, 1.0)
    probs = lam * emp + (1.0 - lam) * backoff_probs
    probs = np.maximum(probs, 1e-7)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


class GPUByteNgramPrior(nn.Module):
    """Fast GPU-resident 0..4-order Witten-Bell smoothed byte prior.

    Outputs for input byte sequence x of shape (B, T):
      - log_p_next: (B, T, 256) float32 natural log P_stat(v | x_{<=t}) for predicting x_{t+1}
      - entropy_next: (B, T) float32 H(P_stat(. | x_{<=t})) in bits [0, 8]
      - surprise_curr: (B, T) float32 -log2 P_stat(x_t | x_{<t}) in bits
    """

    def __init__(
        self,
        all_logp: torch.Tensor,      # (R, 256) float16, natural log probs
        all_entropy: torch.Tensor,   # (R,) float32, entropy in bits
        map2: torch.Tensor,          # (65536,) int32 -> row index in all_logp (0 = miss)
        keys3: torch.Tensor,         # (K3,) int64 sorted 3-byte keys
        rows3: torch.Tensor,         # (K3,) int32 -> row index in all_logp
        keys4: torch.Tensor,         # (K4,) int64 sorted 4-byte keys
        rows4: torch.Tensor,         # (K4,) int32 -> row index in all_logp
        surprise_threshold: float,   # calibrated threshold for entropy chunking
        mean_surprise: float,
        std_surprise: float,
        mean_entropy: float,
        std_entropy: float,
    ):
        super().__init__()
        self.register_buffer("all_logp", all_logp)
        self.register_buffer("all_entropy", all_entropy)
        self.register_buffer("map2", map2)
        self.register_buffer("keys3", keys3)
        self.register_buffer("rows3", rows3)
        self.register_buffer("keys4", keys4)
        self.register_buffer("rows4", rows4)
        self.surprise_threshold = float(surprise_threshold)
        self.mean_surprise = float(mean_surprise)
        self.std_surprise = float(max(std_surprise, 1e-4))
        self.mean_entropy = float(mean_entropy)
        self.std_entropy = float(max(std_entropy, 1e-4))

    @classmethod
    def fit(
        cls,
        data: np.ndarray,
        max_k2: int = 16384,
        max_k3: int = 32768,
        max_k4: int = 32768,
        min_count2: int = 2,
        min_count3: int = 4,
        min_count4: int = 6,
        wb_gamma: float = 1.0,
        target_chunk_rate: float = 0.25,
    ) -> "GPUByteNgramPrior":
        """Fit 0..4-order Witten-Bell smoothed byte prior on a 1D uint8 numpy array."""
        assert data.dtype == np.uint8 and data.ndim == 1
        x = data.astype(np.int64)
        n = len(x)

        # --- Order 0 (Unigram, row 0) ---
        c0 = np.bincount(x, minlength=256).astype(np.float32)
        p0 = (c0 + 1.0) / (n + 256.0)  # (256,)

        # --- Order 1 (Bigram, rows 1..256) ---
        pair1 = x[:-1] * 256 + x[1:]
        c1 = np.bincount(pair1, minlength=256 * 256).reshape(256, 256).astype(np.int32)
        p1 = _witten_bell_blend(c1, np.broadcast_to(p0[None, :], (256, 256)), gamma=wb_gamma)

        # --- Order 2 (Trigram, exact 65536 lookup map) ---
        ctx2 = (x[:-2] << 8) | x[1:-1]
        keys2, c2 = _top_k_contexts(ctx2, x[2:], max_k=max_k2, min_count=min_count2)
        backoff2 = p1[keys2 & 0xFF]  # suffix is last byte
        p2 = _witten_bell_blend(c2, backoff2, gamma=wb_gamma) if len(keys2) > 0 else np.empty((0, 256), dtype=np.float32)

        row_off_1 = 1
        row_off_2 = row_off_1 + 256
        map2_np = np.zeros(65536, dtype=np.int32)
        if len(keys2) > 0:
            map2_np[keys2] = np.arange(len(keys2), dtype=np.int32) + row_off_2

        # --- Order 3 (4-gram) ---
        ctx3 = (x[:-3] << 16) | (x[1:-2] << 8) | x[2:-1]
        keys3, c3 = _top_k_contexts(ctx3, x[3:], max_k=max_k3, min_count=min_count3)
        if len(keys3) > 0:
            suf2 = keys3 & 0xFFFF
            r2 = map2_np[suf2]
            backoff3 = np.where(
                (r2 > 0)[:, None],
                p2[np.maximum(r2 - row_off_2, 0)] if len(keys2) > 0 else p1[keys3 & 0xFF],
                p1[keys3 & 0xFF],
            )
            p3 = _witten_bell_blend(c3, backoff3, gamma=wb_gamma)
        else:
            p3 = np.empty((0, 256), dtype=np.float32)
        row_off_3 = row_off_2 + len(keys2)
        rows3_np = np.arange(len(keys3), dtype=np.int32) + row_off_3

        # --- Order 4 (5-gram) ---
        ctx4 = (x[:-4] << 24) | (x[1:-3] << 16) | (x[2:-2] << 8) | x[3:-1]
        keys4, c4 = _top_k_contexts(ctx4, x[4:], max_k=max_k4, min_count=min_count4)
        if len(keys4) > 0:
            suf3 = keys4 & 0xFFFFFF
            # Lookup suf3 in sorted keys3
            pos3 = np.searchsorted(keys3, suf3) if len(keys3) > 0 else np.zeros_like(suf3)
            pos3_clip = np.minimum(pos3, max(len(keys3) - 1, 0))
            hit3 = (len(keys3) > 0) & (pos3 < len(keys3)) & (keys3[pos3_clip] == suf3) if len(keys3) > 0 else np.zeros(len(keys4), dtype=bool)

            suf2_from4 = keys4 & 0xFFFF
            r2_from4 = map2_np[suf2_from4]
            b_fallback = np.where(
                (r2_from4 > 0)[:, None],
                p2[np.maximum(r2_from4 - row_off_2, 0)] if len(keys2) > 0 else p1[keys4 & 0xFF],
                p1[keys4 & 0xFF],
            )
            backoff4 = np.where(
                hit3[:, None],
                p3[pos3_clip] if len(keys3) > 0 else b_fallback,
                b_fallback,
            )
            p4 = _witten_bell_blend(c4, backoff4, gamma=wb_gamma)
        else:
            p4 = np.empty((0, 256), dtype=np.float32)
        row_off_4 = row_off_3 + len(keys3)
        rows4_np = np.arange(len(keys4), dtype=np.int32) + row_off_4

        # Stack all probability rows: [row 0: p0, rows 1..256: p1, p2, p3, p4]
        all_p = np.concatenate([p0[None, :], p1, p2, p3, p4], axis=0).astype(np.float32)
        all_logp_np = np.log(np.maximum(all_p, 1e-7)).astype(np.float32)
        all_ent_np = -(all_p * (all_logp_np / LN2)).sum(axis=1).astype(np.float32)

        prior = cls(
            all_logp=torch.from_numpy(all_logp_np.astype(np.float16)),
            all_entropy=torch.from_numpy(all_ent_np),
            map2=torch.from_numpy(map2_np),
            keys3=torch.from_numpy(keys3.astype(np.int64)),
            rows3=torch.from_numpy(rows3_np),
            keys4=torch.from_numpy(keys4.astype(np.int64)),
            rows4=torch.from_numpy(rows4_np),
            surprise_threshold=3.5,
            mean_surprise=2.5,
            std_surprise=2.0,
            mean_entropy=2.5,
            std_entropy=1.5,
        )

        # Calibrate surprise threshold & normalization stats on a small contiguous probe slice
        probe_len = min(200_000, n)
        probe_x = torch.from_numpy(data[:probe_len].astype(np.int64)).unsqueeze(0)
        with torch.no_grad():
            _, ent, surp = prior(probe_x)
        surp_np = surp[0].numpy()
        ent_np = ent[0].numpy()
        prior.surprise_threshold = float(np.quantile(surp_np, 1.0 - target_chunk_rate))
        prior.mean_surprise = float(surp_np.mean())
        prior.std_surprise = float(max(surp_np.std(), 1e-4))
        prior.mean_entropy = float(ent_np.mean())
        prior.std_entropy = float(max(ent_np.std(), 1e-4))
        return prior

    @torch.no_grad()
    def _lookup_rows(self, x: torch.Tensor) -> torch.Tensor:
        """For each position t in (B, T), return the longest-matched context row index in all_logp.

        Context at position t is (..., x_{t-2}, x_{t-1}, x_t), strictly causal (<= t).
        """
        B, T = x.shape
        device = x.device
        # Order 1 row: 1 + x_t
        rows = (x + 1).to(torch.int32)

        if T >= 2:
            key2 = (x[:, :-1] << 8) | x[:, 1:]
            r2 = self.map2[key2]  # (B, T-1)
            rows[:, 1:] = torch.where(r2 > 0, r2, rows[:, 1:])

        if T >= 3 and self.keys3.numel() > 0:
            key3 = (x[:, :-2] << 16) | (x[:, 1:-1] << 8) | x[:, 2:]
            flat3 = key3.reshape(-1)
            pos3 = torch.searchsorted(self.keys3, flat3)
            pos3_clip = pos3.clamp(max=self.keys3.numel() - 1)
            hit3 = (pos3 < self.keys3.numel()) & (self.keys3[pos3_clip] == flat3)
            r3 = torch.where(hit3, self.rows3[pos3_clip], torch.zeros_like(pos3_clip, dtype=torch.int32))
            r3 = r3.view(B, T - 2)
            rows[:, 2:] = torch.where(r3 > 0, r3, rows[:, 2:])

        if T >= 4 and self.keys4.numel() > 0:
            key4 = (x[:, :-3] << 24) | (x[:, 1:-2] << 16) | (x[:, 2:-1] << 8) | x[:, 3:]
            flat4 = key4.reshape(-1)
            pos4 = torch.searchsorted(self.keys4, flat4)
            pos4_clip = pos4.clamp(max=self.keys4.numel() - 1)
            hit4 = (pos4 < self.keys4.numel()) & (self.keys4[pos4_clip] == flat4)
            r4 = torch.where(hit4, self.rows4[pos4_clip], torch.zeros_like(pos4_clip, dtype=torch.int32))
            r4 = r4.view(B, T - 3)
            rows[:, 3:] = torch.where(r4 > 0, r4, rows[:, 3:])

        return rows

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly causal statistical prior signals for byte batch x: (B, T) int64.

        Returns:
            log_p_next:    (B, T, 256) float32, natural log P_stat(v | x_{<=t})
            entropy_next:  (B, T) float32, H(P_stat(. | x_{<=t})) in bits
            surprise_curr: (B, T) float32, -log2 P_stat(x_t | x_{<t}) in bits
        """
        B, T = x.shape
        rows_next = self._lookup_rows(x)  # (B, T), row for context x_{<=t}
        log_p_next = self.all_logp[rows_next].float()  # (B, T, 256)
        entropy_next = self.all_entropy[rows_next]     # (B, T)

        # Surprise of current byte x_t uses context x_{<t}:
        # For t=0, context is empty -> row 0 (unigram).
        # For t>=1, context is x_{<=t-1} -> rows_next[:, t-1].
        rows_prev = torch.zeros_like(rows_next)
        if T > 1:
            rows_prev[:, 1:] = rows_next[:, :-1]
        logp_x_t = self.all_logp[rows_prev, x].float()  # (B, T)
        surprise_curr = (-logp_x_t / LN2).clamp(min=0.0, max=20.0)
        return log_p_next, entropy_next, surprise_curr

    def normalized_entropy_features(
        self,
        entropy_next: torch.Tensor,
        surprise_curr: torch.Tensor,
    ) -> torch.Tensor:
        """Return compact causal 3D entropy feature vector per byte: (B, T, 3)."""
        s_norm = (surprise_curr - self.mean_surprise) / self.std_surprise
        h_norm = (entropy_next - self.mean_entropy) / self.std_entropy
        # Local causal surprise delta: S_t - S_{t-1}
        s_prev = torch.zeros_like(s_norm)
        if s_norm.size(1) > 1:
            s_prev[:, 1:] = s_norm[:, :-1]
        s_delta = s_norm - s_prev
        return torch.stack([s_norm, h_norm, s_delta], dim=-1)

    def deployed_size_bytes(self) -> int:
        """Total persistent byte size required to deploy this prior table."""
        total = 0
        for buf in self.buffers():
            total += buf.numel() * buf.element_size()
        return int(total)

    def deployed_size_mb(self) -> float:
        return self.deployed_size_bytes() / (1024.0 * 1024.0)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "meta": {
                    "surprise_threshold": self.surprise_threshold,
                    "mean_surprise": self.mean_surprise,
                    "std_surprise": self.std_surprise,
                    "mean_entropy": self.mean_entropy,
                    "std_entropy": self.std_entropy,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "GPUByteNgramPrior":
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        sd = ckpt["state_dict"]
        meta = ckpt["meta"]
        return cls(
            all_logp=sd["all_logp"],
            all_entropy=sd["all_entropy"],
            map2=sd["map2"],
            keys3=sd["keys3"],
            rows3=sd["rows3"],
            keys4=sd["keys4"],
            rows4=sd["rows4"],
            **meta,
        )


def build_or_load_oof_priors(
    train_data: np.ndarray,
    fold_split_idx: int,
    cache_dir: str | Path,
    tag: str,
    target_chunk_rate: float = 0.25,
) -> Tuple[GPUByteNgramPrior, GPUByteNgramPrior, GPUByteNgramPrior]:
    """Build or load cached 2-fold OOF priors + full train prior.

    - prior_for_fold_a: fitted ONLY on Fold B (train[fold_split_idx:])
    - prior_for_fold_b: fitted ONLY on Fold A (train[:fold_split_idx])
    - prior_full:       fitted on full train (used ONLY for val/test evaluation)
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    p_a_path = cache_dir / f"prior_{tag}_forA.pt"
    p_b_path = cache_dir / f"prior_{tag}_forB.pt"
    p_f_path = cache_dir / f"prior_{tag}_full.pt"

    if p_a_path.exists() and p_b_path.exists() and p_f_path.exists():
        print(f"[prior] Loading cached OOF priors ({tag}) from {cache_dir} ...")
        return (
            GPUByteNgramPrior.load(p_a_path),
            GPUByteNgramPrior.load(p_b_path),
            GPUByteNgramPrior.load(p_f_path),
        )

    print(f"[prior] Fitting 2-fold OOF Witten-Bell 0..4-gram priors ({tag}) ...")
    # Scale table capacity moderately for large (e.g. 90MB) corpora while staying compact on VRAM
    is_large = len(train_data) >= 50_000_000
    k3 = 49152 if is_large else 32768
    k4 = 49152 if is_large else 32768
    fold_a = train_data[:fold_split_idx]
    fold_b = train_data[fold_split_idx:]
    prior_for_a = GPUByteNgramPrior.fit(fold_b, max_k3=k3, max_k4=k4, target_chunk_rate=target_chunk_rate)
    gc.collect()
    prior_for_b = GPUByteNgramPrior.fit(fold_a, max_k3=k3, max_k4=k4, target_chunk_rate=target_chunk_rate)
    gc.collect()
    prior_full = GPUByteNgramPrior.fit(train_data, max_k3=k3, max_k4=k4, target_chunk_rate=target_chunk_rate)
    gc.collect()

    # Align chunk threshold across folds to full-train calibrated threshold for consistency
    for p in (prior_for_a, prior_for_b):
        p.surprise_threshold = prior_full.surprise_threshold
        p.mean_surprise = prior_full.mean_surprise
        p.std_surprise = prior_full.std_surprise
        p.mean_entropy = prior_full.mean_entropy
        p.std_entropy = prior_full.std_entropy

    prior_for_a.save(p_a_path)
    prior_for_b.save(p_b_path)
    prior_full.save(p_f_path)
    print(
        f"[prior] Done! Rows={prior_full.all_logp.size(0)}, "
        f"size={prior_full.deployed_size_mb():.2f} MB, "
        f"threshold={prior_full.surprise_threshold:.2f} bits, "
        f"mean_S={prior_full.mean_surprise:.2f} bits"
    )
    return prior_for_a, prior_for_b, prior_full


# ===========================================================================
# V4: Ultra-Compact Sparse Top-K Quantized Byte N-gram Prior (~1.4 MB)
# ===========================================================================

_LOGP_MIN = -16.0
_LOGP_SCALE = 16.0 / 255.0  # uint8 [0..255] -> logp in [-16.0, 0.0]
_INT32_SHIFT = 1 << 31


def _quantize_logp_u8(logp: np.ndarray) -> np.ndarray:
    """Quantize natural log-probabilities in [-16, 0] to uint8 [0..255]."""
    q = np.rint(np.clip(-logp, 0.0, 16.0) / _LOGP_SCALE)
    return np.clip(q, 0, 255).astype(np.uint8)


def _sparsify_probs_topk_backed(
    probs: np.ndarray,
    last_bytes: np.ndarray,
    base_logp_hat: np.ndarray,   # (257, 256) float64, rows 1..256 are Order-1
    base_p_hat: np.ndarray,      # (257, 256) float64 normalized
    top_k: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compress dense (R, 256) prob matrix into Top-K uint8 IDs + uint8 logp + Order-1-backed tail_log_scale.

    For any non-top-K byte v:
        P_hat(v | ctx) = exp(tail_log_scale) * P_1_hat(v | last_byte)
    Guarantees exact normalization sum_v P_hat(v) == 1.0 AND preserves realistic bigram backoff
    across all 256 bytes at ZERO extra storage bytes!
    """
    R = probs.shape[0]
    if R == 0:
        return (
            np.empty((0, top_k), dtype=np.uint8),
            np.empty((0, top_k), dtype=np.uint8),
            np.empty((0,), dtype=np.float16),
            np.empty((0,), dtype=np.float16),
        )

    part = np.argpartition(probs, -top_k, axis=1)[:, -top_k:]  # (R, K)
    row_idx = np.arange(R)[:, None]
    top_p = probs[row_idx, part]
    ord_desc = np.argsort(-top_p, axis=1)
    topk_ids = part[row_idx, ord_desc].astype(np.uint8)
    top_p = top_p[row_idx, ord_desc].astype(np.float64)

    min_tail_total = 1e-4
    top_sum = top_p.sum(axis=1, keepdims=True)
    cap = 1.0 - min_tail_total
    scale_down = np.where(top_sum > cap, cap / np.maximum(top_sum, 1e-12), 1.0)
    top_p = np.maximum(top_p * scale_down, 1e-7)

    topk_logp_q = _quantize_logp_u8(np.log(top_p))
    top_logp_hat = -topk_logp_q.astype(np.float64) * _LOGP_SCALE
    top_p_hat = np.exp(top_logp_hat)

    overflow = top_p_hat.sum(axis=1) >= (1.0 - min_tail_total)
    if np.any(overflow):
        ov_idx = np.flatnonzero(overflow)
        for _ in range(4):
            still = top_p_hat[ov_idx].sum(axis=1) >= (1.0 - min_tail_total)
            if not np.any(still):
                break
            fix = ov_idx[still]
            topk_logp_q[fix] = np.minimum(topk_logp_q[fix].astype(np.int32) + 1, 255).astype(np.uint8)
            top_logp_hat[fix] = -topk_logp_q[fix].astype(np.float64) * _LOGP_SCALE
            top_p_hat[fix] = np.exp(top_logp_hat[fix])

    sum_top_hat = top_p_hat.sum(axis=1)
    rem_mass = np.maximum(1.0 - sum_top_hat, min_tail_total)

    # Order-1 backoff mass outside top-K for each row's last_byte
    b_rows = last_bytes.astype(np.int64) + 1  # rows 1..256 in base tables
    # Vectorized computation in chunks to keep RAM tiny
    tail_log_scale = np.empty((R,), dtype=np.float64)
    ent_bits = np.empty((R,), dtype=np.float32)
    chunk = 8192
    for s in range(0, R, chunk):
        e = min(s + chunk, R)
        br = b_rows[s:e]
        p1_c = base_p_hat[br]       # (C, 256)
        lp1_c = base_logp_hat[br]   # (C, 256)
        ids_c = topk_ids[s:e].astype(np.int64)
        c_idx = np.arange(e - s)[:, None]

        p1_top_sum = p1_c[c_idx, ids_c].sum(axis=1)
        b_tail = np.maximum(1.0 - p1_top_sum, 1e-6)
        t_scale = rem_mass[s:e] / b_tail
        t_lscale = np.log(np.maximum(t_scale, 1e-12))
        tail_log_scale[s:e] = t_lscale

        # Exact reconstructed distribution for exact Shannon entropy
        full_lp = lp1_c + t_lscale[:, None]
        full_p = p1_c * t_scale[:, None]
        full_lp[c_idx, ids_c] = top_logp_hat[s:e]
        full_p[c_idx, ids_c] = top_p_hat[s:e]
        ent_bits[s:e] = -(full_p * (full_lp / LN2)).sum(axis=1)

    return topk_ids, topk_logp_q, tail_log_scale.astype(np.float16), ent_bits.astype(np.float16)


class CompactByteNgramPrior(nn.Module):
    """V4 Ultra-Compact GPU-resident 0..4-order Witten-Bell Byte Prior (~1.4 MB deployed).

    Memory-saving layout:
      - Order 0+1 (257 rows): dense (257, 256) uint8 quantized log-probs (~65 KB)
      - Order 2..4 (R_hi rows): sparse Top-K (default K=12) uint8 IDs + uint8 log-probs
        + fp16 tail_logp + fp16 entropy (~28 bytes/row instead of 516 bytes/row => 18x smaller!)
      - Keys: uint16 map2 (128 KB), int32 keys3, shifted-int32 keys4 (no separate rows3/rows4!)

    Supports BOTH:
      - Parallel full-sequence forward(x: (B, T)) -> (log_p_next, entropy_next, surprise_curr)
      - True O(1) single-byte streaming lookup step(...) for fast autoregressive inference & AC.
    """

    def __init__(
        self,
        base_logp_q: torch.Tensor,    # (257, 256) uint8
        topk_ids: torch.Tensor,       # (R_hi, K) uint8
        topk_logp_q: torch.Tensor,    # (R_hi, K) uint8
        tail_logp: torch.Tensor,      # (R_hi,) float16
        all_entropy: torch.Tensor,    # (257 + R_hi,) float16
        map2: torch.Tensor,           # (65536,) int16 -> row idx in [0..32767] (0 = miss)
        keys3: torch.Tensor,          # (K3,) int32 sorted 3-byte keys
        keys4: torch.Tensor,          # (K4,) int32 sorted shifted 4-byte keys (u32 - 2^31)
        row_off_3: int,
        row_off_4: int,
        surprise_threshold: float,
        mean_surprise: float,
        std_surprise: float,
        mean_entropy: float,
        std_entropy: float,
    ):
        super().__init__()
        self.register_buffer("base_logp_q", base_logp_q)
        self.register_buffer("topk_ids", topk_ids)
        self.register_buffer("topk_logp_q", topk_logp_q)
        self.register_buffer("tail_logp", tail_logp)
        self.register_buffer("all_entropy", all_entropy)
        self.register_buffer("map2", map2)
        self.register_buffer("keys3", keys3)
        self.register_buffer("keys4", keys4)
        self.row_off_3 = int(row_off_3)
        self.row_off_4 = int(row_off_4)
        self.top_k = int(topk_ids.size(1)) if topk_ids.ndim == 2 else 0
        self.surprise_threshold = float(surprise_threshold)
        self.mean_surprise = float(mean_surprise)
        self.std_surprise = float(max(std_surprise, 1e-4))
        self.mean_entropy = float(mean_entropy)
        self.std_entropy = float(max(std_entropy, 1e-4))

    def deployed_size_bytes(self) -> int:
        total = 0
        for buf in self.buffers():
            total += buf.numel() * buf.element_size()
        return int(total)

    def deployed_size_mb(self) -> float:
        return self.deployed_size_bytes() / (1024.0 * 1024.0)

    def num_rows(self) -> int:
        return int(self.all_entropy.numel())

    @classmethod
    def fit(
        cls,
        data: np.ndarray,
        max_k2: int = 8192,
        max_k3: int = 16384,
        max_k4: int = 16384,
        top_k: int = 12,
        min_count2: int = 2,
        min_count3: int = 4,
        min_count4: int = 6,
        wb_gamma: float = 1.0,
        target_chunk_rate: float = 0.25,
    ) -> "CompactByteNgramPrior":
        """Fit compact 0..4-order Witten-Bell smoothed byte prior on a 1D uint8 numpy array."""
        assert data.dtype == np.uint8 and data.ndim == 1
        assert max_k2 + 257 <= 32767, "max_k2 + 257 must fit in int16 map2"
        x = data.astype(np.int64)
        n = len(x)

        # --- Order 0 (row 0) & Order 1 (rows 1..256) ---
        c0 = np.bincount(x, minlength=256).astype(np.float32)
        p0 = (c0 + 1.0) / (n + 256.0)
        pair1 = x[:-1] * 256 + x[1:]
        c1 = np.bincount(pair1, minlength=256 * 256).reshape(256, 256).astype(np.int32)
        p1 = _witten_bell_blend(c1, np.broadcast_to(p0[None, :], (256, 256)), gamma=wb_gamma)

        # --- Order 2 (rows 257 .. 257+K2-1) ---
        ctx2 = (x[:-2] << 8) | x[1:-1]
        keys2, c2 = _top_k_contexts(ctx2, x[2:], max_k=max_k2, min_count=min_count2)
        backoff2 = p1[keys2 & 0xFF]
        p2 = _witten_bell_blend(c2, backoff2, gamma=wb_gamma) if len(keys2) > 0 else np.empty((0, 256), dtype=np.float32)

        row_off_2 = 257
        map2_np = np.zeros(65536, dtype=np.int16)
        if len(keys2) > 0:
            map2_np[keys2] = (np.arange(len(keys2), dtype=np.int32) + row_off_2).astype(np.int16)

        # --- Order 3 ---
        ctx3 = (x[:-3] << 16) | (x[1:-2] << 8) | x[2:-1]
        keys3, c3 = _top_k_contexts(ctx3, x[3:], max_k=max_k3, min_count=min_count3)
        if len(keys3) > 0:
            suf2 = keys3 & 0xFFFF
            r2 = map2_np[suf2].astype(np.int32)
            backoff3 = np.where(
                (r2 > 0)[:, None],
                p2[np.maximum(r2 - row_off_2, 0)] if len(keys2) > 0 else p1[keys3 & 0xFF],
                p1[keys3 & 0xFF],
            )
            p3 = _witten_bell_blend(c3, backoff3, gamma=wb_gamma)
        else:
            p3 = np.empty((0, 256), dtype=np.float32)
        row_off_3 = row_off_2 + len(keys2)

        # --- Order 4 ---
        ctx4 = (x[:-4] << 24) | (x[1:-3] << 16) | (x[2:-2] << 8) | x[3:-1]
        keys4, c4 = _top_k_contexts(ctx4, x[4:], max_k=max_k4, min_count=min_count4)
        if len(keys4) > 0:
            suf3 = keys4 & 0xFFFFFF
            pos3 = np.searchsorted(keys3, suf3) if len(keys3) > 0 else np.zeros_like(suf3)
            pos3_clip = np.minimum(pos3, max(len(keys3) - 1, 0))
            hit3 = (len(keys3) > 0) & (pos3 < len(keys3)) & (keys3[pos3_clip] == suf3) if len(keys3) > 0 else np.zeros(len(keys4), dtype=bool)

            suf2_from4 = keys4 & 0xFFFF
            r2_from4 = map2_np[suf2_from4].astype(np.int32)
            b_fallback = np.where(
                (r2_from4 > 0)[:, None],
                p2[np.maximum(r2_from4 - row_off_2, 0)] if len(keys2) > 0 else p1[keys4 & 0xFF],
                p1[keys4 & 0xFF],
            )
            backoff4 = np.where(
                hit3[:, None],
                p3[pos3_clip] if len(keys3) > 0 else b_fallback,
                b_fallback,
            )
            p4 = _witten_bell_blend(c4, backoff4, gamma=wb_gamma)
        else:
            p4 = np.empty((0, 256), dtype=np.float32)
        row_off_4 = row_off_3 + len(keys3)

        # Compress Order 0+1 dense uint8 (exact log-normalized so sum_v exp(base_logp_hat) == 1)
        base_p = np.concatenate([p0[None, :], p1], axis=0).astype(np.float64)
        base_logp_q = _quantize_logp_u8(np.log(np.maximum(base_p, 1e-7)))
        base_logp_hat = -base_logp_q.astype(np.float64) * _LOGP_SCALE
        # Exact log-softmax normalization constant stored via re-quantization accuracy
        base_p_hat = np.exp(base_logp_hat)
        base_z = base_p_hat.sum(axis=1, keepdims=True)
        base_p_hat = base_p_hat / base_z
        base_logp_hat_norm = np.log(np.maximum(base_p_hat, 1e-12))
        base_ent = -(base_p_hat * (base_logp_hat_norm / LN2)).sum(axis=1).astype(np.float16)

        # Compress Order 2..4 via Order-1-backed sparse Top-K + exact normalized tail scale
        hi_p = np.concatenate([p2, p3, p4], axis=0).astype(np.float32)
        last_bytes = np.concatenate(
            [
                (keys2 & 0xFF).astype(np.uint8),
                (keys3 & 0xFF).astype(np.uint8),
                (keys4 & 0xFF).astype(np.uint8),
            ],
            axis=0,
        )
        del p0, p1, p2, p3, p4, c1, c2, c3, c4
        topk_ids, topk_logp_q, tail_logp, hi_ent = _sparsify_probs_topk_backed(
            hi_p, last_bytes, base_logp_hat_norm, base_p_hat, top_k=top_k
        )
        del hi_p, last_bytes
        all_ent = np.concatenate([base_ent, hi_ent], axis=0)

        # Compact order-preserving int32 keys (keys4 shifted by -2^31)
        keys3_i32 = keys3.astype(np.int32)
        keys4_i32 = (keys4 - _INT32_SHIFT).astype(np.int32)

        return cls(
            base_logp_q=torch.from_numpy(base_logp_q),
            topk_ids=torch.from_numpy(topk_ids),
            topk_logp_q=torch.from_numpy(topk_logp_q),
            tail_logp=torch.from_numpy(tail_logp),
            all_entropy=torch.from_numpy(all_ent),
            map2=torch.from_numpy(map2_np),
            keys3=torch.from_numpy(keys3_i32),
            keys4=torch.from_numpy(keys4_i32),
            row_off_3=row_off_3,
            row_off_4=row_off_4,
            surprise_threshold=3.5,
            mean_surprise=2.5,
            std_surprise=2.0,
            mean_entropy=2.5,
            std_entropy=1.5,
        )

    @torch.no_grad()
    def _lookup_rows(self, x: torch.Tensor) -> torch.Tensor:
        """Strictly causal longest-match row lookup for x: (B, T) int64 -> rows: (B, T) int32."""
        B, T = x.shape
        rows = (x + 1).to(torch.int32)

        if T >= 2:
            key2 = (x[:, :-1] << 8) | x[:, 1:]
            r2 = self.map2[key2].to(torch.int32)
            rows[:, 1:] = torch.where(r2 > 0, r2, rows[:, 1:])

        if T >= 3 and self.keys3.numel() > 0:
            key3 = ((x[:, :-2] << 16) | (x[:, 1:-1] << 8) | x[:, 2:]).to(torch.int32)
            flat3 = key3.reshape(-1)
            pos3 = torch.searchsorted(self.keys3, flat3)
            pos3_clip = pos3.clamp(max=self.keys3.numel() - 1)
            hit3 = (pos3 < self.keys3.numel()) & (self.keys3[pos3_clip] == flat3)
            r3 = torch.where(
                hit3,
                (pos3_clip + self.row_off_3).to(torch.int32),
                torch.zeros_like(pos3_clip, dtype=torch.int32),
            ).view(B, T - 2)
            rows[:, 2:] = torch.where(r3 > 0, r3, rows[:, 2:])

        if T >= 4 and self.keys4.numel() > 0:
            key4_u64 = (x[:, :-3] << 24) | (x[:, 1:-2] << 16) | (x[:, 2:-1] << 8) | x[:, 3:]
            key4 = (key4_u64 - _INT32_SHIFT).to(torch.int32)
            flat4 = key4.reshape(-1)
            pos4 = torch.searchsorted(self.keys4, flat4)
            pos4_clip = pos4.clamp(max=self.keys4.numel() - 1)
            hit4 = (pos4 < self.keys4.numel()) & (self.keys4[pos4_clip] == flat4)
            r4 = torch.where(
                hit4,
                (pos4_clip + self.row_off_4).to(torch.int32),
                torch.zeros_like(pos4_clip, dtype=torch.int32),
            ).view(B, T - 3)
            rows[:, 3:] = torch.where(r4 > 0, r4, rows[:, 3:])

        return rows

    @torch.no_grad()
    def _base_logp_norm(self, base_rows: torch.Tensor) -> torch.Tensor:
        """Dequantized & log-softmax-normalized base (Order 0/1) log-probs."""
        lp = -self.base_logp_q[base_rows].float() * _LOGP_SCALE
        return torch.log_softmax(lp, dim=-1)

    @torch.no_grad()
    def _gather_full_logp(self, rows: torch.Tensor, last_bytes: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Reconstruct dense (..., 256) float32 natural log-probs using Order-1-backed sparse Top-K."""
        orig_shape = rows.shape
        r = rows.reshape(-1).long()
        N = r.numel()
        out = torch.empty((N, 256), device=rows.device, dtype=torch.float32)

        is_base = r < 257
        if is_base.any():
            out[is_base] = self._base_logp_norm(r[is_base])

        is_hi = ~is_base
        if is_hi.any():
            assert last_bytes is not None, "last_bytes required for Order-1-backed high-order rows"
            hi_idx = r[is_hi] - 257
            lb = last_bytes.reshape(-1).long()[is_hi] + 1  # rows 1..256
            base_lp = self._base_logp_norm(lb)             # (N_hi, 256)
            hi_out = base_lp + self.tail_logp[hi_idx].float().unsqueeze(-1)
            ids = self.topk_ids[hi_idx].long()
            vals = -self.topk_logp_q[hi_idx].float() * _LOGP_SCALE
            hi_out.scatter_(1, ids, vals)
            out[is_hi] = hi_out

        return out.view(*orig_shape, 256)

    @torch.no_grad()
    def _gather_scalar_logp(
        self,
        rows: torch.Tensor,
        target_bytes: torch.Tensor,
        last_bytes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fetch log P_stat(target_byte | row, last_byte) WITHOUT materializing (..., 256)."""
        orig_shape = rows.shape
        r = rows.reshape(-1).long()
        b = target_bytes.reshape(-1).long()
        out = torch.empty_like(r, dtype=torch.float32)

        is_base = r < 257
        if is_base.any():
            base_lp = self._base_logp_norm(r[is_base])
            out[is_base] = base_lp[torch.arange(base_lp.size(0), device=r.device), b[is_base]]

        is_hi = ~is_base
        if is_hi.any():
            assert last_bytes is not None
            hi_idx = r[is_hi] - 257
            b_hi_l = b[is_hi]
            b_hi = b_hi_l.to(torch.uint8).unsqueeze(-1)
            ids = self.topk_ids[hi_idx]
            match = ids == b_hi
            any_match = match.any(dim=-1)
            match_slot = match.float().argmax(dim=-1)
            matched_val = -self.topk_logp_q[hi_idx, match_slot].float() * _LOGP_SCALE

            lb = last_bytes.reshape(-1).long()[is_hi] + 1
            base_lp = self._base_logp_norm(lb)
            p1_val = base_lp[torch.arange(base_lp.size(0), device=r.device), b_hi_l]
            tail_val = p1_val + self.tail_logp[hi_idx].float()
            out[is_hi] = torch.where(any_match, matched_val, tail_val)

        return out.view(*orig_shape)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = x.shape
        rows_next = self._lookup_rows(x)
        log_p_next = self._gather_full_logp(rows_next, last_bytes=x)
        entropy_next = self.all_entropy[rows_next.long()].float()

        rows_prev = torch.zeros_like(rows_next)
        prev_x = torch.zeros_like(x)
        if T > 1:
            rows_prev[:, 1:] = rows_next[:, :-1]
            prev_x[:, 1:] = x[:, :-1]
        logp_x_t = self._gather_scalar_logp(rows_prev, x, last_bytes=prev_x)
        surprise_curr = (-logp_x_t / LN2).clamp(min=0.0, max=20.0)
        return log_p_next, entropy_next, surprise_curr

    def normalized_entropy_features(
        self,
        entropy_next: torch.Tensor,
        surprise_curr: torch.Tensor,
    ) -> torch.Tensor:
        """Return compact causal 3D entropy feature vector per byte: (B, T, 3)."""
        s_norm = (surprise_curr - self.mean_surprise) / self.std_surprise
        h_norm = (entropy_next - self.mean_entropy) / self.std_entropy
        s_prev = torch.zeros_like(s_norm)
        if s_norm.size(1) > 1:
            s_prev[:, 1:] = s_norm[:, :-1]
        s_delta = s_norm - s_prev
        return torch.stack([s_norm, h_norm, s_delta], dim=-1)

    @torch.no_grad()
    def init_step_state(self, batch_size: int, device: torch.device) -> dict:
        """Initialize O(1) streaming prior lookup state."""
        return {
            "hist": torch.zeros((batch_size, 4), dtype=torch.long, device=device),
            "len": 0,
            "prev_row": torch.zeros((batch_size,), dtype=torch.int32, device=device),
            "prev_s_norm": torch.zeros((batch_size,), dtype=torch.float32, device=device),
        }

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,  # (B,) int64
        state: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """True O(1) single-byte prior lookup matching forward(x) bit-for-bit.

        Returns:
            log_p_next:    (B, 256) float32
            entropy_next:  (B,) float32
            surprise_curr: (B,) float32
            e_feat:        (B, 3) float32
        """
        hist = state["hist"]  # (B, 4)
        hist = torch.cat([hist[:, 1:], x_t.unsqueeze(1)], dim=1)
        new_len = state["len"] + 1

        # Surprise of x_t using context row from t-1 (whose last byte was hist[:, 3] before shift)
        prev_byte = state["hist"][:, 3]
        logp_x_t = self._gather_scalar_logp(state["prev_row"], x_t, last_bytes=prev_byte)
        surprise_curr = (-logp_x_t / LN2).clamp(min=0.0, max=20.0)

        # Longest-match row for updated context x_{<=t}
        row = (x_t + 1).to(torch.int32)
        if new_len >= 2:
            k2 = (hist[:, 2] << 8) | hist[:, 3]
            r2 = self.map2[k2].to(torch.int32)
            row = torch.where(r2 > 0, r2, row)
        if new_len >= 3 and self.keys3.numel() > 0:
            k3 = ((hist[:, 1] << 16) | (hist[:, 2] << 8) | hist[:, 3]).to(torch.int32)
            pos3 = torch.searchsorted(self.keys3, k3)
            pos3_clip = pos3.clamp(max=self.keys3.numel() - 1)
            hit3 = (pos3 < self.keys3.numel()) & (self.keys3[pos3_clip] == k3)
            row = torch.where(hit3, (pos3_clip + self.row_off_3).to(torch.int32), row)
        if new_len >= 4 and self.keys4.numel() > 0:
            k4_u64 = (hist[:, 0] << 24) | (hist[:, 1] << 16) | (hist[:, 2] << 8) | hist[:, 3]
            k4 = (k4_u64 - _INT32_SHIFT).to(torch.int32)
            pos4 = torch.searchsorted(self.keys4, k4)
            pos4_clip = pos4.clamp(max=self.keys4.numel() - 1)
            hit4 = (pos4 < self.keys4.numel()) & (self.keys4[pos4_clip] == k4)
            row = torch.where(hit4, (pos4_clip + self.row_off_4).to(torch.int32), row)

        log_p_next = self._gather_full_logp(row, last_bytes=x_t)
        entropy_next = self.all_entropy[row.long()].float()

        s_norm = (surprise_curr - self.mean_surprise) / self.std_surprise
        h_norm = (entropy_next - self.mean_entropy) / self.std_entropy
        s_delta = s_norm - state["prev_s_norm"]
        e_feat = torch.stack([s_norm, h_norm, s_delta], dim=-1)

        state["hist"] = hist
        state["len"] = new_len
        state["prev_row"] = row
        state["prev_s_norm"] = s_norm
        return log_p_next, entropy_next, surprise_curr, e_feat

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "compact_v4",
                "state_dict": self.state_dict(),
                "meta": {
                    "row_off_3": self.row_off_3,
                    "row_off_4": self.row_off_4,
                    "surprise_threshold": self.surprise_threshold,
                    "mean_surprise": self.mean_surprise,
                    "std_surprise": self.std_surprise,
                    "mean_entropy": self.mean_entropy,
                    "std_entropy": self.std_entropy,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "CompactByteNgramPrior":
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        sd = ckpt["state_dict"]
        meta = ckpt["meta"]
        return cls(
            base_logp_q=sd["base_logp_q"],
            topk_ids=sd["topk_ids"],
            topk_logp_q=sd["topk_logp_q"],
            tail_logp=sd["tail_logp"],
            all_entropy=sd["all_entropy"],
            map2=sd["map2"],
            keys3=sd["keys3"],
            keys4=sd["keys4"],
            **meta,
        )


def _calibrate_oof_stats(
    prior_for_a: CompactByteNgramPrior,
    prior_for_b: CompactByteNgramPrior,
    fold_a: np.ndarray,
    fold_b: np.ndarray,
    target_chunk_rate: float = 0.25,
    n_windows_per_fold: int = 10,
    window_len: int = 20_000,
) -> dict:
    """Strictly Out-Of-Fold, uniformly-spaced calibration across the entire training corpus.

    Eliminates both in-sample surprise underestimation and first-200KB topic bias (P1-2 fix).
    """
    surp_list = []
    ent_list = []
    for pr, arr in ((prior_for_a, fold_a), (prior_for_b, fold_b)):
        n = len(arr)
        wlen = min(window_len, n)
        if n <= wlen:
            starts = [0]
        else:
            starts = np.linspace(0, n - wlen, num=n_windows_per_fold, dtype=np.int64)
        for st in starts:
            chunk = torch.from_numpy(arr[st : st + wlen].astype(np.int64)).unsqueeze(0)
            with torch.no_grad():
                _, ent, surp = pr(chunk)
            surp_list.append(surp[0].numpy())
            ent_list.append(ent[0].numpy())
    surp_all = np.concatenate(surp_list, axis=0)
    ent_all = np.concatenate(ent_list, axis=0)
    return {
        "surprise_threshold": float(np.quantile(surp_all, 1.0 - target_chunk_rate)),
        "mean_surprise": float(surp_all.mean()),
        "std_surprise": float(max(surp_all.std(), 1e-4)),
        "mean_entropy": float(ent_all.mean()),
        "std_entropy": float(max(ent_all.std(), 1e-4)),
    }


def build_or_load_compact_oof_priors(
    train_data: np.ndarray,
    fold_split_idx: int,
    cache_dir: str | Path,
    tag: str,
    max_k2: int = 8192,
    max_k3: int = 16384,
    max_k4: int = 16384,
    top_k: int = 12,
    target_chunk_rate: float = 0.25,
) -> Tuple[CompactByteNgramPrior, CompactByteNgramPrior, CompactByteNgramPrior]:
    """Build or load V4 Compact (~1.4 MB) 2-fold OOF priors with strictly OOF stats calibration."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec = f"{tag}_compact_o1backed_k{max_k2}_{max_k3}_{max_k4}_top{top_k}"
    p_a_path = cache_dir / f"prior_{spec}_forA.pt"
    p_b_path = cache_dir / f"prior_{spec}_forB.pt"
    p_f_path = cache_dir / f"prior_{spec}_full.pt"

    if p_a_path.exists() and p_b_path.exists() and p_f_path.exists():
        print(f"[prior-v4] Loading cached compact OOF priors ({spec}) ...")
        pa = CompactByteNgramPrior.load(p_a_path)
        pb = CompactByteNgramPrior.load(p_b_path)
        pf = CompactByteNgramPrior.load(p_f_path)
        print(f"[prior-v4] Loaded! Deployed size = {pf.deployed_size_mb():.2f} MB (rows={pf.num_rows()})")
        return pa, pb, pf

    print(f"[prior-v4] Fitting compact 2-fold OOF Witten-Bell priors ({spec}) ...")
    fold_a = train_data[:fold_split_idx]
    fold_b = train_data[fold_split_idx:]
    prior_for_a = CompactByteNgramPrior.fit(
        fold_b, max_k2=max_k2, max_k3=max_k3, max_k4=max_k4, top_k=top_k, target_chunk_rate=target_chunk_rate
    )
    gc.collect()
    prior_for_b = CompactByteNgramPrior.fit(
        fold_a, max_k2=max_k2, max_k3=max_k3, max_k4=max_k4, top_k=top_k, target_chunk_rate=target_chunk_rate
    )
    gc.collect()
    prior_full = CompactByteNgramPrior.fit(
        train_data, max_k2=max_k2, max_k3=max_k3, max_k4=max_k4, top_k=top_k, target_chunk_rate=target_chunk_rate
    )
    gc.collect()

    # Strictly OOF uniformly-spaced calibration across both folds
    cal = _calibrate_oof_stats(prior_for_a, prior_for_b, fold_a, fold_b, target_chunk_rate=target_chunk_rate)
    for p in (prior_for_a, prior_for_b, prior_full):
        p.surprise_threshold = cal["surprise_threshold"]
        p.mean_surprise = cal["mean_surprise"]
        p.std_surprise = cal["std_surprise"]
        p.mean_entropy = cal["mean_entropy"]
        p.std_entropy = cal["std_entropy"]

    prior_for_a.save(p_a_path)
    prior_for_b.save(p_b_path)
    prior_full.save(p_f_path)
    print(
        f"[prior-v4] Done! Rows={prior_full.num_rows()}, "
        f"Deployed Size={prior_full.deployed_size_mb():.2f} MB, "
        f"OOF mean_S={cal['mean_surprise']:.2f}±{cal['std_surprise']:.2f}, "
        f"OOF mean_H={cal['mean_entropy']:.2f}±{cal['std_entropy']:.2f}"
    )
    return prior_for_a, prior_for_b, prior_full


def load_any_prior(path: str | Path, map_location: str | torch.device = "cpu"):
    """Load either V1-V3 GPUByteNgramPrior or V4 CompactByteNgramPrior automatically."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("format") == "compact_v4":
        return CompactByteNgramPrior.load(path, map_location=map_location)
    return GPUByteNgramPrior.load(path, map_location=map_location)
