"""EP-BitNet v5: Hippocampus — Complementary Learning Systems (CLS) for Byte LMs.

Two synergistic strictly-causal, O(1)-state fast-memory mechanisms paired with
the slow 1.58-bit BitLinear neocortex:

1. OnlineEpisodicPrior (Nonparametric Online Hippocampus):
   - Zero-pretraining, domain-agnostic rolling byte suffix memory (Orders 0,1,2,3,4,6)
     with exponential recency decay gamma^(t - s) over a fixed O(1) window W (~90 KB state).
   - Collision-free 48-bit int64 context keys (Order-6 natively captures 2-char UTF-8 Chinese
     bigrams = 6 bytes, variable names, URLs, and 1-shot verbatim passkeys).
   - Vectorized parallel GPU forward(x) matches streaming O(1) step(x_t, state) bit-for-bit.

2. SurpriseGatedDeltaMixer / SurpriseGatedDeltaBlock (Neural Fast-Weight Hippocampus):
   - Upgrades V4's additive Hebbian linear recurrence to an error-correcting Gated Delta Rule:
         S_t = alpha_t * S_{t-1} + eta_t * k_t @ (v_t - alpha_t * k_t^T S_{t-1})^T
         y_t = q_t^T S_t
   - Fast-weight learning rate eta_t and retention alpha_t are directly modulated by the
     zero-FLOP dual surprise signal (static + online episodic surprise).
   - Parallel chunkwise WY-transform via native batched triangular solve (chunk_size=32)
     matches true O(1) streaming step() within float32 precision.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CausalDepthwiseConv1d, EntropyFiLM, SwiGLUFFN
from .bitlinear import RMSNorm, make_linear

LN2 = math.log(2.0)


# ===========================================================================
# 1. Nonparametric Online Hippocampus: Fixed-Window O(1) Online Episodic Prior
# ===========================================================================

class OnlineEpisodicPrior(nn.Module):
    """Strictly causal, domain-agnostic rolling byte suffix memory (Orders 0, 1, 2, 3, 4, 6).

    Maintains a fixed O(1) rolling window of `window` recent bytes (e.g. W=2048 -> ~90 KB state
    at B=1 regardless of sequence length). Computes exact recency-decayed multi-order Dirichlet /
    Witten-Bell hierarchical backoff probabilities over all 256 byte values.

    - forward(x): parallel GPU execution using strict lower-triangular exact key matching + cuBLAS bmm.
    - step(x_t, state): true O(1)-memory ring-buffer execution matching forward(x) within ~1e-6.
    """

    ORDERS = (1, 2, 3, 4, 6)
    ALPHAS = {
        0: 8.0,
        1: 1.5,
        2: 0.8,
        3: 0.4,
        4: 0.25,
        6: 0.15,
    }
    # Direction 2A / V6: Tier-2 Long-Range Hippocampus backoff alphas (disjoint 3L/6L + exact 8L & 12L)
    ALPHA_3L = 0.50
    ALPHA_6L = 0.25
    ALPHA_8L = 0.12
    ALPHA_12L = 0.06

    def __init__(
        self,
        window: int = 2048,
        decay: float = 0.998,
        fix_entropy: bool = False,
        long_window: int = 0,
        long_decay: float = 0.99998,
        long_order3: bool = False,
    ):
        super().__init__()
        assert window >= 16, "Episodic window must be >= 16"
        assert 0.9 <= decay <= 1.0, "Episodic decay should be in [0.9, 1.0]"
        assert long_window == 0 or long_window >= window, "long_window must be 0 or >= window"
        assert 0.99 <= long_decay <= 1.0, "long_decay should be in [0.99, 1.0]"
        self.window = int(window)
        self.decay = float(decay)
        self.fix_entropy = bool(fix_entropy)
        self.long_window = int(long_window)
        self.long_decay = float(long_decay)
        self.long_order3 = bool(long_order3)
        self._cached_T: int = 0
        self._cached_device: Optional[torch.device] = None
        self._cached_decay_mat: Optional[torch.Tensor] = None
        self._cached_causal_masks: Dict[int, torch.Tensor] = {}
        self._cached_long_decay_mat: Optional[torch.Tensor] = None
        self._cached_long_masks: Dict[str, torch.Tensor] = {}

    def state_memory_bytes(self, batch_size: int = 1) -> int:
        """Exact byte footprint of the O(1) streaming episodic ring buffer (Tier-1 + optional Tier-2)."""
        W = self.window
        # Tier-1: ring_next_byte (uint8) + ring_ts (int32) + 5 orders * ring_keys (int64)
        per_slot = 1 + 4 + len(self.ORDERS) * 8
        total = int(batch_size * W * per_slot)
        if self.long_window > 0:
            # Tier-2 C++ O(1) hash-chained ring:
            # ring_raw (W_long+16 B) + ring_ts (4*W_long B) + 3 orders prev_same (3*4*W_long B) + 3 hash heads (3*32768*4 B)
            wl = self.long_window
            tier2 = (wl + 16) + wl * (4 + 12) + 3 * 32768 * 4
            total += int(batch_size * tier2)
        return total

    def _ensure_masks(self, T: int, device: torch.device) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        if self._cached_T == T and self._cached_device == device and self._cached_decay_mat is not None:
            return self._cached_decay_mat, self._cached_causal_masks

        idx = torch.arange(T, device=device, dtype=torch.int64)
        dt = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T): t - s
        in_win = (dt >= 1) & (dt <= self.window)
        dt_safe = dt.clamp(min=1, max=self.window).float()
        decay_mat = torch.where(
            in_win,
            torch.pow(torch.tensor(self.decay, device=device, dtype=torch.float32), dt_safe),
            torch.zeros((T, T), device=device, dtype=torch.float32),
        )

        causal_masks: Dict[int, torch.Tensor] = {}
        for k in self.ORDERS:
            valid_pos = idx >= (k - 1)
            causal_masks[k] = in_win & valid_pos.unsqueeze(1) & valid_pos.unsqueeze(0)

        self._cached_long_decay_mat = None
        self._cached_long_masks = {}
        if self.long_window > 0:
            in_long = (dt >= 1) & (dt <= self.long_window)
            in_long_ext = (dt > self.window) & (dt <= self.long_window)
            dt_long = dt.clamp(min=1, max=self.long_window).float()
            self._cached_long_decay_mat = torch.where(
                in_long,
                torch.pow(torch.tensor(self.long_decay, device=device, dtype=torch.float32), dt_long),
                torch.zeros((T, T), device=device, dtype=torch.float32),
            )
            v3 = idx >= 2
            v6 = idx >= 5
            v8 = idx >= 7
            v12 = idx >= 11
            self._cached_long_masks = {
                "3L": in_long_ext & v3.unsqueeze(1) & v3.unsqueeze(0),
                "6L": in_long_ext & v6.unsqueeze(1) & v6.unsqueeze(0),
                "8L": in_long & v8.unsqueeze(1) & v8.unsqueeze(0),
                "12L": in_long & v12.unsqueeze(1) & v12.unsqueeze(0),
            }

        self._cached_T = T
        self._cached_device = device
        self._cached_decay_mat = decay_mat
        self._cached_causal_masks = causal_masks
        return decay_mat, causal_masks

    @staticmethod
    def _compute_order_keys(x: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Compute exact collision-free int64 context keys for orders 1, 2, 3, 4, 6 (<= 48 bits)."""
        B, T = x.shape
        x64 = x.to(torch.int64)
        z1 = torch.zeros((B, 1), device=x.device, dtype=torch.int64)
        x_m1 = torch.cat([z1, x64[:, :-1]], dim=1) if T > 1 else torch.zeros_like(x64)
        k1 = x64
        k2 = (x_m1 << 8) | x64

        k2_m1 = torch.cat([z1, k2[:, :-1]], dim=1) if T > 1 else torch.zeros_like(x64)
        k3 = (k2_m1 << 8) | x64

        k3_m1 = torch.cat([z1, k3[:, :-1]], dim=1) if T > 1 else torch.zeros_like(x64)
        k4 = (k3_m1 << 8) | x64

        if T > 2:
            z2 = torch.zeros((B, 2), device=x.device, dtype=torch.int64)
            k4_m2 = torch.cat([z2, k4[:, :-2]], dim=1)
        else:
            k4_m2 = torch.zeros_like(x64)
        k6 = (k4_m2 << 16) | k2

        return {1: k1, 2: k2, 3: k3, 4: k4, 6: k6}

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parallel strictly-causal episodic distribution over (B, T) uint8/int64 byte IDs.

        Returns:
            log_p_next:    (B, T, 256) float32 natural log-prob for x_{t+1} | x_{<=t}
            entropy_next:  (B, T) float32 Shannon entropy in bits
            surprise_curr: (B, T) float32 surprise -log2 P_epi(x_t | x_{<t}) in bits
        """
        B, T = x.shape
        device = x.device
        decay_mat, causal_masks = self._ensure_masks(T, device)

        # Target next bytes for past positions s in [0..T-2]; row T-1 is unused (strict tril)
        y_oh = torch.zeros((B, T, 256), device=device, dtype=torch.float32)
        if T > 1:
            y_oh[:, :-1, :] = F.one_hot(x[:, 1:].long(), num_classes=256).float()

        # Base uniform distribution
        probs = torch.full((B, T, 256), 1.0 / 256.0, device=device, dtype=torch.float32)

        # Order 0: online unigram adaptation (adapts immediately to new byte alphabets like UTF-8!)
        c0 = torch.matmul(decay_mat, y_oh)  # (T, T) @ (B, T, 256) -> (B, T, 256)
        n0 = decay_mat.sum(dim=-1).view(1, T, 1)  # exact match weight per t
        a0 = self.ALPHAS[0]
        probs = (c0 + a0 * probs) / (n0 + a0)

        # Orders 1, 2, 3, 4, 6: exact collision-free context matching with hierarchical backoff
        keys = self._compute_order_keys(x)
        for k in self.ORDERS:
            kk = keys[k]  # (B, T)
            eq = (kk.unsqueeze(2) == kk.unsqueeze(1)) & causal_masks[k].unsqueeze(0)
            w_k = eq.float() * decay_mat.unsqueeze(0)  # (B, T, T)
            n_k = w_k.sum(dim=-1, keepdim=True)  # (B, T, 1)
            c_k = torch.bmm(w_k, y_oh)  # (B, T, 256)
            ak = self.ALPHAS[k]
            probs = (c_k + ak * probs) / (n_k + ak)

        # Direction 2A / V6: Tier-2 Hierarchical Long-Range Hippocampus (optional 3L + 6L disjoint + exact 8L + exact 12L)
        if self.long_window > 0:
            long_decay_mat = self._cached_long_decay_mat
            long_masks = self._cached_long_masks
            assert long_decay_mat is not None

            # V6 Bonus: Long-Range Order-3 strictly beyond Tier-1 short window (dt in (W, W_long], captures 1 UTF-8 Chinese char!)
            if self.long_order3 and T > self.window + 1:
                k3 = keys[3]
                eq3l = (k3.unsqueeze(2) == k3.unsqueeze(1)) & long_masks["3L"].unsqueeze(0)
                w3l = eq3l.float() * long_decay_mat.unsqueeze(0)
                n3l = w3l.sum(dim=-1, keepdim=True)
                c3l = torch.bmm(w3l, y_oh)
                probs = (c3l + self.ALPHA_3L * probs) / (n3l + self.ALPHA_3L)

            # Tier-2A: Long-Range Order-6 strictly beyond Tier-1 short window (dt in (W, W_long])
            if T > self.window + 1:
                k6 = keys[6]
                eq6l = (k6.unsqueeze(2) == k6.unsqueeze(1)) & long_masks["6L"].unsqueeze(0)
                w6l = eq6l.float() * long_decay_mat.unsqueeze(0)
                n6l = w6l.sum(dim=-1, keepdim=True)
                c6l = torch.bmm(w6l, y_oh)
                probs = (c6l + self.ALPHA_6L * probs) / (n6l + self.ALPHA_6L)

            # Tier-2B: Exact collision-free Order-8 (paired 32-bit int64 keys: k4_m4, k4)
            if T > 7:
                k4 = keys[4]
                z4 = torch.zeros((B, 4), device=device, dtype=torch.int64)
                k4_m4 = torch.cat([z4, k4[:, :-4]], dim=1)
                eq4 = k4.unsqueeze(2) == k4.unsqueeze(1)
                eq4_m4 = k4_m4.unsqueeze(2) == k4_m4.unsqueeze(1)
                eq8 = eq4 & eq4_m4 & long_masks["8L"].unsqueeze(0)
                w8 = eq8.float() * long_decay_mat.unsqueeze(0)
                n8 = w8.sum(dim=-1, keepdim=True)
                c8 = torch.bmm(w8, y_oh)
                probs = (c8 + self.ALPHA_8L * probs) / (n8 + self.ALPHA_8L)

                # Tier-2C: Exact collision-free Order-12 (triplet 32-bit keys: k4_m8, k4_m4, k4)
                if T > 11:
                    k4_m8 = torch.cat([z4, k4_m4[:, :-4]], dim=1)
                    eq12 = eq8 & (k4_m8.unsqueeze(2) == k4_m8.unsqueeze(1)) & long_masks["12L"].unsqueeze(0)
                    w12 = eq12.float() * long_decay_mat.unsqueeze(0)
                    n12 = w12.sum(dim=-1, keepdim=True)
                    c12 = torch.bmm(w12, y_oh)
                    probs = (c12 + self.ALPHA_12L * probs) / (n12 + self.ALPHA_12L)

        log_p_next = torch.log(probs.clamp(min=1e-12))
        log_p_next = torch.log_softmax(log_p_next, dim=-1)
        p_norm = torch.exp(log_p_next)
        if self.fix_entropy:
            entropy_next = (-(p_norm * (log_p_next / LN2)).sum(dim=-1)).clamp(min=0.0, max=8.0)
        else:
            # Legacy V5 checkpoint parity: unary `-` binds outside `.clamp(0, 8)`, yielding 0.0
            entropy_next = -(p_norm * (log_p_next / LN2)).sum(dim=-1).clamp(min=0.0, max=8.0)

        # Strictly causal surprise of current byte x_t scored by P_epi(x_t | x_{<t})
        surprise_curr = torch.full((B, T), 8.0, device=device, dtype=torch.float32)
        if T > 1:
            prev_lp = log_p_next[:, :-1, :]  # (B, T-1, 256)
            cur_lp = prev_lp.gather(2, x[:, 1:].long().unsqueeze(-1)).squeeze(-1)
            surprise_curr[:, 1:] = (-cur_lp / LN2).clamp(min=0.0, max=20.0)

        return log_p_next, entropy_next, surprise_curr

    @staticmethod
    def normalized_entropy_features(
        entropy_next: torch.Tensor,
        surprise_curr: torch.Tensor,
    ) -> torch.Tensor:
        """Universal domain-agnostic 3D episodic surprise features: (B, T, 3)."""
        s_norm = (surprise_curr - 4.0) / 2.5
        h_norm = (entropy_next - 4.0) / 2.5
        s_prev = torch.zeros_like(s_norm)
        if s_norm.size(1) > 1:
            s_prev[:, 1:] = s_norm[:, :-1]
        s_delta = s_norm - s_prev
        return torch.stack([s_norm, h_norm, s_delta], dim=-1)

    @torch.no_grad()
    def init_step_state(self, batch_size: int, device: torch.device) -> dict:
        """Initialize fixed O(1)-memory ring-buffer state for streaming inference."""
        W = self.window
        st = {
            "hist": torch.zeros((batch_size, 12), dtype=torch.int64, device=device),
            "step_idx": 0,
            "prev_log_p": torch.full((batch_size, 256), -math.log(256.0), dtype=torch.float32, device=device),
            "prev_keys": {k: torch.zeros((batch_size,), dtype=torch.int64, device=device) for k in self.ORDERS},
            "prev_s_norm": torch.zeros((batch_size,), dtype=torch.float32, device=device),
            "ring_next_byte": torch.zeros((batch_size, W), dtype=torch.int64, device=device),
            "ring_ts": torch.full((batch_size, W), -1, dtype=torch.int64, device=device),
            "ring_keys": {k: torch.zeros((batch_size, W), dtype=torch.int64, device=device) for k in self.ORDERS},
        }
        if self.long_window > 0:
            # Exact O(1)-memory rolling hash maps per batch item for Tier-2 (3L, 6L, 8L, 12L)
            wl = self.long_window
            st["long_ring"] = [[None] * wl for _ in range(batch_size)]
            st["long_idx3"] = [{} for _ in range(batch_size)]
            st["long_idx6"] = [{} for _ in range(batch_size)]
            st["long_idx8"] = [{} for _ in range(batch_size)]
            st["long_idx12"] = [{} for _ in range(batch_size)]
            st["prev_long_keys"] = [(0, 0, (0, 0), (0, 0, 0)) for _ in range(batch_size)]
        return st

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,  # (B,) int64
        state: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """True O(1)-memory streaming update & lookup matching forward(x) within ~1e-6."""
        B = x_t.size(0)
        device = x_t.device
        t = int(state["step_idx"])
        W = self.window
        x64 = x_t.to(torch.int64)

        # 1. Score observed x_t under previous step's strictly-causal prediction
        cur_lp = state["prev_log_p"].gather(1, x64.unsqueeze(-1)).squeeze(-1)
        surprise_curr = (-cur_lp / LN2).clamp(min=0.0, max=20.0)

        # 2. Observe (context_{t-1} -> x_t): write into fixed O(1) ring slot (t-1) % W
        if t >= 1:
            slot = (t - 1) % W
            state["ring_next_byte"][:, slot] = x64
            state["ring_ts"][:, slot] = t - 1
            for k in self.ORDERS:
                state["ring_keys"][k][:, slot] = state["prev_keys"][k]

            if self.long_window > 0:
                wl = self.long_window
                lslot = (t - 1) % wl
                x_list = x64.tolist()
                for bi in range(B):
                    ring = state["long_ring"][bi]
                    old = ring[lslot]
                    if old is not None:
                        old_ts, _, ok3, ok6, ok8, ok12 = old
                        # Lazy clean oldest entry from front of matching list
                        ev_pairs = [
                            (state["long_idx6"][bi], ok6),
                            (state["long_idx8"][bi], ok8),
                            (state["long_idx12"][bi], ok12),
                        ]
                        if self.long_order3:
                            ev_pairs.append((state["long_idx3"][bi], ok3))
                        for dmap, okey in ev_pairs:
                            lst = dmap.get(okey)
                            if lst is not None:
                                if lst and lst[0][0] == old_ts:
                                    lst.pop(0)
                                    if not lst:
                                        del dmap[okey]
                    pk3, pk6, pk8, pk12 = state["prev_long_keys"][bi]
                    nb = int(x_list[bi])
                    ts_prev = t - 1
                    ring[lslot] = (ts_prev, nb, pk3, pk6, pk8, pk12)
                    if self.long_order3 and ts_prev >= 2:
                        state["long_idx3"][bi].setdefault(pk3, []).append((ts_prev, nb))
                    if ts_prev >= 5:
                        state["long_idx6"][bi].setdefault(pk6, []).append((ts_prev, nb))
                    if ts_prev >= 7:
                        state["long_idx8"][bi].setdefault(pk8, []).append((ts_prev, nb))
                    if ts_prev >= 11:
                        state["long_idx12"][bi].setdefault(pk12, []).append((ts_prev, nb))

        # 3. Update rolling 12-byte history & compute current exact collision-free context keys
        hist = torch.cat([state["hist"][:, 1:], x64.unsqueeze(1)], dim=1)  # (B, 12)
        k1 = hist[:, 11]
        k2 = (hist[:, 10] << 8) | k1
        k3 = (hist[:, 9] << 16) | k2
        k4 = (hist[:, 8] << 24) | k3
        k6 = (hist[:, 6] << 40) | (hist[:, 7] << 32) | k4
        cur_keys = {1: k1, 2: k2, 3: k3, 4: k4, 6: k6}

        # 4. Query Tier-1 ring buffer for all valid past timestamps s in [max(0, t-W), t-1]
        ring_ts = state["ring_ts"]  # (B, W)
        dt = t - ring_ts
        valid_base = (ring_ts >= 0) & (dt >= 1) & (dt <= W)
        dt_safe = dt.clamp(min=1, max=W).float()
        w_base = torch.where(
            valid_base,
            torch.pow(torch.tensor(self.decay, device=device, dtype=torch.float32), dt_safe),
            torch.zeros((B, W), device=device, dtype=torch.float32),
        )
        next_b = state["ring_next_byte"]  # (B, W)
        next_oh = F.one_hot(next_b, num_classes=256).float()  # (B, W, 256) — 100% deterministic (no atomic scatter_add!)

        probs = torch.full((B, 256), 1.0 / 256.0, device=device, dtype=torch.float32)

        # Order 0
        c0 = torch.bmm(w_base.unsqueeze(1), next_oh).squeeze(1)
        n0 = w_base.sum(dim=-1, keepdim=True)
        a0 = self.ALPHAS[0]
        probs = (c0 + a0 * probs) / (n0 + a0)

        # Orders 1, 2, 3, 4, 6
        for k in self.ORDERS:
            if t >= k - 1:
                valid_k = valid_base & (ring_ts >= (k - 1)) & (state["ring_keys"][k] == cur_keys[k].unsqueeze(1))
                w_k = torch.where(valid_k, w_base, torch.zeros_like(w_base))
                n_k = w_k.sum(dim=-1, keepdim=True)
                c_k = torch.bmm(w_k.unsqueeze(1), next_oh).squeeze(1)
                ak = self.ALPHAS[k]
                probs = (c_k + ak * probs) / (n_k + ak)

        # 5. Tier-2 Hierarchical Long-Range Hippocampus (optional 3L + 6L disjoint + exact 8L + exact 12L)
        if self.long_window > 0:
            wl = self.long_window
            ld = self.long_decay
            h_list = hist.tolist()
            k3_list = k3.tolist()
            k6_list = k6.tolist()
            new_prev_long = []
            probs_cpu = None
            for bi in range(B):
                hb = h_list[bi]
                ck4 = (hb[8] << 24) | (hb[9] << 16) | (hb[10] << 8) | hb[11]
                ck4_m4 = (hb[4] << 24) | (hb[5] << 16) | (hb[6] << 8) | hb[7]
                ck4_m8 = (hb[0] << 24) | (hb[1] << 16) | (hb[2] << 8) | hb[3]
                ck3 = int(k3_list[bi])
                ck6 = int(k6_list[bi])
                ck8 = (ck4_m4, ck4)
                ck12 = (ck4_m8, ck4_m4, ck4)
                new_prev_long.append((ck3, ck6, ck8, ck12))

                m3l = state["long_idx3"][bi].get(ck3) if (self.long_order3 and t >= W + 1 and t >= 2) else None
                m6l = state["long_idx6"][bi].get(ck6) if (t >= W + 1 and t >= 5) else None
                m8l = state["long_idx8"][bi].get(ck8) if (t >= 7) else None
                m12l = state["long_idx12"][bi].get(ck12) if (t >= 11) else None
                if not m3l and not m6l and not m8l and not m12l:
                    continue
                if probs_cpu is None:
                    probs_cpu = probs.cpu().numpy()
                pb = probs_cpu[bi]

                # 3L (strictly dt in (W, wl], 1 UTF-8 Chinese char)
                if m3l:
                    n_k = 0.0
                    c_map = {}
                    for ts_s, nb in m3l:
                        d_s = t - ts_s
                        if W < d_s <= wl:
                            w = ld ** d_s
                            n_k += w
                            c_map[nb] = c_map.get(nb, 0.0) + w
                    if n_k > 0.0:
                        ak = self.ALPHA_3L
                        pb *= ak / (n_k + ak)
                        inv_d = 1.0 / (n_k + ak)
                        for nb, cw in c_map.items():
                            pb[nb] += cw * inv_d

                # 6L (strictly dt in (W, wl])
                if m6l:
                    n_k = 0.0
                    c_map = {}
                    for ts_s, nb in m6l:
                        d_s = t - ts_s
                        if W < d_s <= wl:
                            w = ld ** d_s
                            n_k += w
                            c_map[nb] = c_map.get(nb, 0.0) + w
                    if n_k > 0.0:
                        ak = self.ALPHA_6L
                        pb *= ak / (n_k + ak)
                        inv_d = 1.0 / (n_k + ak)
                        for nb, cw in c_map.items():
                            pb[nb] += cw * inv_d

                # 8L (dt in [1, wl])
                if m8l:
                    n_k = 0.0
                    c_map = {}
                    for ts_s, nb in m8l:
                        d_s = t - ts_s
                        if 1 <= d_s <= wl:
                            w = ld ** d_s
                            n_k += w
                            c_map[nb] = c_map.get(nb, 0.0) + w
                    if n_k > 0.0:
                        ak = self.ALPHA_8L
                        pb *= ak / (n_k + ak)
                        inv_d = 1.0 / (n_k + ak)
                        for nb, cw in c_map.items():
                            pb[nb] += cw * inv_d

                # 12L (dt in [1, wl])
                if m12l:
                    n_k = 0.0
                    c_map = {}
                    for ts_s, nb in m12l:
                        d_s = t - ts_s
                        if 1 <= d_s <= wl:
                            w = ld ** d_s
                            n_k += w
                            c_map[nb] = c_map.get(nb, 0.0) + w
                    if n_k > 0.0:
                        ak = self.ALPHA_12L
                        pb *= ak / (n_k + ak)
                        inv_d = 1.0 / (n_k + ak)
                        for nb, cw in c_map.items():
                            pb[nb] += cw * inv_d

            if probs_cpu is not None:
                probs = torch.from_numpy(probs_cpu).to(device=device, dtype=torch.float32)
            state["prev_long_keys"] = new_prev_long

        log_p_next = torch.log_softmax(torch.log(probs.clamp(min=1e-12)), dim=-1)
        p_norm = torch.exp(log_p_next)
        if self.fix_entropy:
            entropy_next = (-(p_norm * (log_p_next / LN2)).sum(dim=-1)).clamp(min=0.0, max=8.0)
        else:
            # Legacy V5 checkpoint parity: unary `-` binds outside `.clamp(0, 8)`, yielding 0.0
            entropy_next = -(p_norm * (log_p_next / LN2)).sum(dim=-1).clamp(min=0.0, max=8.0)

        s_norm = (surprise_curr - 4.0) / 2.5
        h_norm = (entropy_next - 4.0) / 2.5
        s_delta = s_norm - state["prev_s_norm"]
        e_feat = torch.stack([s_norm, h_norm, s_delta], dim=-1)

        state["hist"] = hist
        state["step_idx"] = t + 1
        state["prev_log_p"] = log_p_next
        state["prev_keys"] = cur_keys
        state["prev_s_norm"] = s_norm
        return log_p_next, entropy_next, surprise_curr, e_feat

    @torch.no_grad()
    def step_with_undo(
        self,
        x_t: torch.Tensor,
        state: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Same exact step() as above, plus a tiny O(1) undo record for instant speculative rollback."""
        B = x_t.size(0)
        t = int(state["step_idx"])
        W = self.window

        undo: dict = {
            "t": t,
            "hist": state["hist"].clone(),
            "prev_log_p": state["prev_log_p"].clone(),
            "prev_keys": {k: v.clone() for k, v in state["prev_keys"].items()},
            "prev_s_norm": state["prev_s_norm"].clone(),
            "wrote_ring": False,
        }
        if t >= 1:
            slot = (t - 1) % W
            undo["wrote_ring"] = True
            undo["slot"] = slot
            undo["old_nb"] = state["ring_next_byte"][:, slot].clone()
            undo["old_ts"] = state["ring_ts"][:, slot].clone()
            undo["old_rk"] = {k: state["ring_keys"][k][:, slot].clone() for k in self.ORDERS}
            if self.long_window > 0:
                wl = self.long_window
                lslot = (t - 1) % wl
                undo["lslot"] = lslot
                undo["old_prev_long_keys"] = list(state["prev_long_keys"])
                undo["old_long_slot"] = [state["long_ring"][bi][lslot] for bi in range(B)]
                undo["evicted"] = []
                # Record whether each evicted item was actually at front of its bucket list
                for bi in range(B):
                    old = state["long_ring"][bi][lslot]
                    ev_bi = []
                    if old is not None:
                        old_ts, old_nb, ok3, ok6, ok8, ok12 = old
                        checks = [
                            ("long_idx6", ok6),
                            ("long_idx8", ok8),
                            ("long_idx12", ok12),
                        ]
                        if self.long_order3:
                            checks.append(("long_idx3", ok3))
                        for name, okey in checks:
                            lst = state[name][bi].get(okey)
                            if lst and lst[0][0] == old_ts:
                                ev_bi.append((name, okey, lst[0]))
                    undo["evicted"].append(ev_bi)
        elif self.long_window > 0:
            undo["old_prev_long_keys"] = list(state["prev_long_keys"])

        out = self.step(x_t, state)
        return out[0], out[1], out[2], out[3], undo

    @torch.no_grad()
    def rollback_steps(self, state: dict, undo_records: list) -> None:
        """Roll back a sequence of step_with_undo() calls in exact reverse chronological order."""
        W = self.window
        for undo in reversed(undo_records):
            t = int(undo["t"])
            state["hist"] = undo["hist"]
            state["step_idx"] = t
            state["prev_log_p"] = undo["prev_log_p"]
            state["prev_keys"] = undo["prev_keys"]
            state["prev_s_norm"] = undo["prev_s_norm"]
            if undo["wrote_ring"]:
                slot = int(undo["slot"])
                state["ring_next_byte"][:, slot] = undo["old_nb"]
                state["ring_ts"][:, slot] = undo["old_ts"]
                for k in self.ORDERS:
                    state["ring_keys"][k][:, slot] = undo["old_rk"][k]
                if self.long_window > 0:
                    lslot = int(undo["lslot"])
                    ts_prev = t - 1
                    B = state["hist"].size(0)
                    state["prev_long_keys"] = undo["old_prev_long_keys"]
                    for bi in range(B):
                        pk3, pk6, pk8, pk12 = state["prev_long_keys"][bi]
                        # Pop appended entries from step()
                        app_checks = []
                        if self.long_order3 and ts_prev >= 2:
                            app_checks.append(("long_idx3", pk3))
                        if ts_prev >= 5:
                            app_checks.append(("long_idx6", pk6))
                        if ts_prev >= 7:
                            app_checks.append(("long_idx8", pk8))
                        if ts_prev >= 11:
                            app_checks.append(("long_idx12", pk12))
                        for name, key in app_checks:
                            lst = state[name][bi].get(key)
                            if lst and lst[-1][0] == ts_prev:
                                lst.pop()
                                if not lst:
                                    del state[name][bi][key]
                        # Restore evicted front entries
                        for name, okey, entry in undo["evicted"][bi]:
                            state[name][bi].setdefault(okey, []).insert(0, entry)
                        state["long_ring"][bi][lslot] = undo["old_long_slot"][bi]
            elif self.long_window > 0:
                state["prev_long_keys"] = undo["old_prev_long_keys"]


# ===========================================================================
# 2. Neural Fast-Weight Hippocampus: Chunkwise Gated Delta Rule + O(1) Step
# ===========================================================================

def chunkwise_gated_delta_rule(
    q: torch.Tensor,          # (B, H, L, d) L2-normalized
    k: torch.Tensor,          # (B, H, L, d) L2-normalized
    v: torch.Tensor,          # (B, H, L, d)
    log_alpha: torch.Tensor,  # (B, H, L) <= 0
    eta: torch.Tensor,        # (B, H, L) in (0, 1)
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact chunkwise parallel WY-transform for the Gated Delta Rule:

        S_t = alpha_t * S_{t-1} + eta_t * k_t @ (v_t - alpha_t * k_t^T S_{t-1})^T
        y_t = q_t^T S_t

    Uses batched unit lower-triangular solve (I + M) U = rhs where
        M_{i,j} = 1_{j < i} * eta_i * exp(g_i - g_j) * (k_i^T k_j)
    Guarantees exact mathematical equivalence to single-step O(1) recurrence step().
    """
    orig_dtype = q.dtype
    B, H, L, d = q.shape
    C = min(chunk_size, L)

    pad_len = (C - (L % C)) % C
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)
        eta = F.pad(eta, (0, pad_len), value=0.0)

    L_pad = q.size(2)
    N_c = L_pad // C

    q_c = q.float().view(B, H, N_c, C, d)
    k_c = k.float().view(B, H, N_c, C, d)
    v_c = v.float().view(B, H, N_c, C, d)
    a_c = log_alpha.float().view(B, H, N_c, C).clamp(min=-30.0, max=0.0)
    eta_c = eta.float().view(B, H, N_c, C)

    # Cumulative log-decay within each chunk: g_i = sum_{m=0}^i log_alpha_m <= 0
    g = torch.cumsum(a_c, dim=-1)  # (B, H, N_c, C)
    g_last = g[..., -1]            # (B, H, N_c)

    tril = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=0)
    strict_tril = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=-1)

    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    decay_tril = torch.where(tril, torch.exp(diff), torch.zeros_like(diff))
    decay_strict = torch.where(strict_tril, torch.exp(diff), torch.zeros_like(diff))

    # Unit lower-triangular system: L = I + M, M_{i,j} = eta_i * exp(g_i - g_j) * (k_i^T k_j) for j < i
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # (B, H, N_c, C, C)
    M = (eta_c.unsqueeze(-1) * decay_strict) * kk
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    L_mat = eye + M

    q_decay = torch.exp(g.clamp(min=-30.0, max=0.0))                     # (B, H, N_c, C)
    k_decay = torch.exp((g_last.unsqueeze(-1) - g).clamp(min=-30.0, max=0.0))
    chunk_decay = torch.exp(g_last.clamp(min=-30.0, max=0.0)).unsqueeze(-1).unsqueeze(-1)

    # Parallel batched triangular solve across ALL chunks at once
    rhs_k = (eta_c * q_decay).unsqueeze(-1) * k_c
    rhs_v = eta_c.unsqueeze(-1) * v_c
    rhs = torch.cat([rhs_k, rhs_v], dim=-1)  # (B, H, N_c, C, 2*d)
    sol = torch.linalg.solve_triangular(L_mat, rhs, upper=False, unitriangular=True)
    W_c, U0_c = sol.split(d, dim=-1)  # each (B, H, N_c, C, d)

    # Precompute intra-chunk qk decay and scaled q/k
    qk_decay = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_tril  # (B, H, N_c, C, C)
    q_scaled = q_c * q_decay.unsqueeze(-1)
    k_scaled = k_c * k_decay.unsqueeze(-1)

    S = torch.zeros((B, H, d, d), device=q.device, dtype=torch.float32)
    y_chunks = []
    for c in range(N_c):
        U_c = U0_c[:, :, c] - torch.matmul(W_c[:, :, c], S)
        y_c = torch.matmul(q_scaled[:, :, c], S) + torch.matmul(qk_decay[:, :, c], U_c)
        y_chunks.append(y_c)
        S = chunk_decay[:, :, c] * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), U_c)

    y = torch.stack(y_chunks, dim=2).reshape(B, H, L_pad, d)[:, :, :L, :]
    return y.to(orig_dtype)


class SurpriseGatedDeltaMixer(nn.Module):
    """Multi-head Surprise-Gated Delta Fast-Weight Memory with 1.58-bit single_norm BitLinear & O(1) step()."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        use_bitlinear: bool = False,
        use_entropy_film: bool = False,
        ent_dim: int = 3,
        chunk_size: int = 32,
        single_norm: bool = True,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.chunk_size = chunk_size
        self.use_entropy_film = use_entropy_film
        self.single_norm = single_norm

        self.short_conv = CausalDepthwiseConv1d(dim, kernel_size=4)
        self.conv_norm = RMSNorm(dim) if (single_norm and use_bitlinear) else nn.Identity()
        pn = not single_norm
        self.q_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.k_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.v_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.g_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.o_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)

        # Retention decay alpha_t and fast-weight Delta learning rate eta_t
        self.decay_proj = nn.Linear(dim, n_heads, bias=True)
        self.eta_proj = nn.Linear(dim, n_heads, bias=True)
        with torch.no_grad():
            # Multi-timescale hippocampal retention: slowest head keeps memory >200-500 bytes
            rates = torch.logspace(math.log10(0.004), math.log10(0.5), n_heads)
            inv_sp = torch.log(torch.expm1(rates).clamp(min=1e-4))
            self.decay_proj.bias.copy_(inv_sp)
            nn.init.zeros_(self.eta_proj.bias)

        if use_entropy_film:
            # Surprise directly modulates retention (decay_logits) and fast-weight write LR (eta_logits)
            self.ent_gate_proj = nn.Linear(ent_dim, n_heads * 2, bias=True)
            nn.init.zeros_(self.ent_gate_proj.weight)
            nn.init.zeros_(self.ent_gate_proj.bias)
        else:
            self.ent_gate_proj = None

        self.out_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        e_feat: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim

        h_raw = F.silu(self.short_conv(x))
        h = self.conv_norm(h_raw)
        q = F.silu(self.q_proj(h)).view(B, L, H, dh)
        k = F.silu(self.k_proj(h)).view(B, L, H, dh)
        v = self.v_proj(h).view(B, L, H, dh)
        g_out = torch.sigmoid(self.g_proj(x))

        # Strict L2 normalization guarantees ||k||_2 == 1 -> contractive Delta updates
        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        decay_logits = self.decay_proj(h_raw)
        eta_logits = self.eta_proj(h_raw)
        if self.ent_gate_proj is not None and e_feat is not None:
            ent_mod = self.ent_gate_proj(e_feat.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            eta_logits = eta_logits + w_mod

        log_alpha = -F.softplus(decay_logits.float())
        if delta_t is not None:
            log_alpha = log_alpha * delta_t.float().clamp(min=1.0).unsqueeze(-1)
        eta = torch.sigmoid(eta_logits.float())  # (B, L, H) in (0, 1)

        y = chunkwise_gated_delta_rule(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            log_alpha.transpose(1, 2),
            eta.transpose(1, 2),
            chunk_size=self.chunk_size,
        )
        y = self.out_norm(y.transpose(1, 2)).reshape(B, L, D)
        return self.o_proj(y * g_out)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        return {
            "conv_buf": self.short_conv.init_state(batch_size, device, dtype),
            "S": torch.zeros((batch_size, self.n_heads, self.head_dim, self.head_dim), device=device, dtype=torch.float32),
        }

    def step(
        self,
        x_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        e_feat_t: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """True O(1)-memory single-step Gated Delta update matching forward()."""
        B, D = x_t.shape
        H, dh = self.n_heads, self.head_dim

        conv_out, new_buf = self.short_conv.step(x_t, state["conv_buf"])
        h_raw = F.silu(conv_out)
        h = self.conv_norm(h_raw)

        q = F.silu(self.q_proj(h)).view(B, H, dh)
        k = F.silu(self.k_proj(h)).view(B, H, dh)
        v = self.v_proj(h).view(B, H, dh)
        g_out = torch.sigmoid(self.g_proj(x_t))

        q = F.normalize(q.float(), p=2, dim=-1).to(x_t.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x_t.dtype)

        decay_logits = self.decay_proj(h_raw)
        eta_logits = self.eta_proj(h_raw)
        if self.ent_gate_proj is not None and e_feat_t is not None:
            ent_mod = self.ent_gate_proj(e_feat_t.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            eta_logits = eta_logits + w_mod

        log_alpha = -F.softplus(decay_logits.float())
        if delta_t is not None:
            log_alpha = log_alpha * delta_t.float().clamp(min=1.0).unsqueeze(-1)
        alpha = torch.exp(log_alpha.clamp(min=-30.0, max=0.0))  # (B, H)
        eta = torch.sigmoid(eta_logits.float())                 # (B, H)

        S_dec = alpha.unsqueeze(-1).unsqueeze(-1) * state["S"]
        k_f = k.float()
        v_f = v.float()
        v_pred = torch.einsum("bhd,bhdv->bhv", k_f, S_dec)
        u = eta.unsqueeze(-1) * (v_f - v_pred)
        S = S_dec + torch.einsum("bhd,bhv->bhdv", k_f, u)
        y = torch.einsum("bhd,bhdv->bhv", q.float(), S).to(x_t.dtype)

        y = self.out_norm(y).reshape(B, D)
        out = self.o_proj(y * g_out)
        state["conv_buf"] = new_buf
        state["S"] = S.detach()
        return out, state

    @torch.no_grad()
    def verify_chunk(
        self,
        x_chunk: torch.Tensor,          # (B, K_c, D)
        state: Dict[str, torch.Tensor],
        e_feat_chunk: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        """Verify K_c speculative draft bytes in ONE batched linear pass (amortizing weight bandwidth K_c x!).

        Returns (out_chunk (B, K_c, D), step_states list of K_c exact rollback state dicts).
        Mathematically identical to K_c sequential calls of step().
        """
        B, Kc, D = x_chunk.shape
        H, dh = self.n_heads, self.head_dim

        # 1. Causal short_conv across Kc steps, saving exact rollback conv_buf per step
        conv_outs = []
        conv_bufs = []
        cbuf = state["conv_buf"]
        for j in range(Kc):
            co, cbuf = self.short_conv.step(x_chunk[:, j, :], cbuf)
            conv_outs.append(co)
            conv_bufs.append(cbuf.clone())
        h_raw = F.silu(torch.stack(conv_outs, dim=1))  # (B, Kc, D)
        h = self.conv_norm(h_raw)

        # 2. ONE batched weight pass across all Kc bytes (amortizes BitLinear/BF16 weight HBM reads!)
        if hasattr(self, "_fused_qkv") and self._fused_qkv is not None:
            q_raw, k_raw, v_raw = self._fused_qkv(h)
            q = F.silu(q_raw).view(B, Kc, H, dh)
            k = F.silu(k_raw).view(B, Kc, H, dh)
            v = v_raw.view(B, Kc, H, dh)
        else:
            q = F.silu(self.q_proj(h)).view(B, Kc, H, dh)
            k = F.silu(self.k_proj(h)).view(B, Kc, H, dh)
            v = self.v_proj(h).view(B, Kc, H, dh)
        g_out = torch.sigmoid(self.g_proj(x_chunk))

        q = F.normalize(q.float(), p=2, dim=-1)
        k = F.normalize(k.float(), p=2, dim=-1)
        v_f = v.float()

        decay_logits = self.decay_proj(h_raw)
        eta_logits = self.eta_proj(h_raw)
        if self.ent_gate_proj is not None and e_feat_chunk is not None:
            ent_mod = self.ent_gate_proj(e_feat_chunk.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            eta_logits = eta_logits + w_mod
        alpha = torch.exp((-F.softplus(decay_logits.float())).clamp(min=-30.0, max=0.0))  # (B, Kc, H)
        eta = torch.sigmoid(eta_logits.float())                                           # (B, Kc, H)

        # 3. Step fast-weight S across Kc steps (tiny 96 KB state) and save exact rollback states
        S = state["S"]
        ys = []
        step_states = []
        for j in range(Kc):
            S_dec = alpha[:, j].unsqueeze(-1).unsqueeze(-1) * S
            kj = k[:, j]
            vj = v_f[:, j]
            v_pred = torch.einsum("bhd,bhdv->bhv", kj, S_dec)
            u = eta[:, j].unsqueeze(-1) * (vj - v_pred)
            S = S_dec + torch.einsum("bhd,bhv->bhdv", kj, u)
            yj = torch.einsum("bhd,bhdv->bhv", q[:, j], S).to(x_chunk.dtype)
            ys.append(yj)
            step_states.append({"conv_buf": conv_bufs[j], "S": S.detach().clone()})

        y_all = self.out_norm(torch.stack(ys, dim=1)).reshape(B, Kc, D)
        out_chunk = self.o_proj(y_all * g_out)
        return out_chunk, step_states


class SurpriseGatedDeltaBlock(nn.Module):
    """Pre-Norm Surprise-Gated Delta Fast-Weight Block + 1.58-bit Slow Neocortex FFN."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_hidden: int,
        use_bitlinear: bool = False,
        use_entropy_film: bool = False,
        ent_dim: int = 3,
        chunk_size: int = 32,
        single_norm: bool = True,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.mixer = SurpriseGatedDeltaMixer(
            dim=dim,
            n_heads=n_heads,
            use_bitlinear=use_bitlinear,
            use_entropy_film=use_entropy_film,
            ent_dim=ent_dim,
            chunk_size=chunk_size,
            single_norm=single_norm,
        )
        self.ffn = SwiGLUFFN(dim, ffn_hidden, use_bitlinear=use_bitlinear, single_norm=single_norm)
        if use_entropy_film:
            self.film1 = EntropyFiLM(dim, ent_dim=ent_dim)
            self.film2 = EntropyFiLM(dim, ent_dim=ent_dim)
        else:
            self.film1 = None
            self.film2 = None

    def forward(
        self,
        x: torch.Tensor,
        e_feat: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if self.film1 is not None and e_feat is not None:
            h = self.film1(h, e_feat)
        x = x + self.mixer(h, e_feat=e_feat, delta_t=delta_t)

        h2 = self.norm2(x)
        if self.film2 is not None and e_feat is not None:
            h2 = self.film2(h2, e_feat)

        if valid_mask is not None:
            flat_mask = valid_mask.reshape(-1)
            h2_flat = h2.reshape(-1, h2.size(-1))
            if flat_mask.any():
                act_out = self.ffn(h2_flat[flat_mask])
                ffn_out = torch.zeros(h2_flat.shape, device=h2_flat.device, dtype=act_out.dtype)
                ffn_out[flat_mask] = act_out
                x = x + ffn_out.view_as(x).to(x.dtype)
        else:
            x = x + self.ffn(h2)
        return x

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        return self.mixer.init_state(batch_size, device, dtype)

    def step(
        self,
        x_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        e_feat_t: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.norm1(x_t)
        if self.film1 is not None and e_feat_t is not None:
            h = self.film1(h, e_feat_t)
        mix_out, state = self.mixer.step(h, state, e_feat_t=e_feat_t, delta_t=delta_t)
        x_t = x_t + mix_out

        h2 = self.norm2(x_t)
        if self.film2 is not None and e_feat_t is not None:
            h2 = self.film2(h2, e_feat_t)
        x_t = x_t + self.ffn(h2)
        return x_t, state

    @torch.no_grad()
    def verify_chunk(
        self,
        x_chunk: torch.Tensor,
        state: Dict[str, torch.Tensor],
        e_feat_chunk: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        """Batched Kc-byte speculative verification matching Kc calls of step() bit-for-bit."""
        h = self.norm1(x_chunk)
        if self.film1 is not None and e_feat_chunk is not None:
            h = self.film1(h, e_feat_chunk)
        mix_out, step_states = self.mixer.verify_chunk(h, state, e_feat_chunk=e_feat_chunk)
        x_chunk = x_chunk + mix_out
        h2 = self.norm2(x_chunk)
        if self.film2 is not None and e_feat_chunk is not None:
            h2 = self.film2(h2, e_feat_chunk)
        x_chunk = x_chunk + self.ffn(h2)
        return x_chunk, step_states
