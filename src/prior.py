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
        f"threshold={prior_full.surprise_threshold:.2f} bits, "
        f"mean_S={prior_full.mean_surprise:.2f} bits"
    )
    return prior_for_a, prior_for_b, prior_full
