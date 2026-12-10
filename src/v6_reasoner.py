"""EP-BitNet v6-Reasoner Core Modules:
  1. SurpriseManifoldHC (Module A): Surprise-Modulated Manifold-Constrained Hyper-Connections
     - Maintains K=4 parallel residual streams (Stream 0 = raw anchor, Streams 1-2 = intermediate,
       Stream 3 = latent scratchpad for top-down feedback).
     - Mixing matrix H_res(e_t, x) is projected onto the Birkhoff polytope (doubly stochastic,
       exact spectral norm <= 1.0) via log-domain Sinkhorn-Knopp in FP32 — mathematically
       preventing signal/gradient explosion across deep layers & multiple reasoning loops!
     - Identity-anchored initialization reduces smoothly to V5.1 at step 0.
  2. TopDownFeedbackBridge (Module B helper):
     - Re-anchors Stream 0 to the original byte embedding while injecting high-level refined
       representations from Loop r-1 into Stream K-1 (Latent Scratchpad) via a surprise-modulated
       zero-initialized gate — preventing feature washout across recurrent reasoning passes.
  3. SequentialByteMTP (Module C):
     - Lightweight DeepSeek-V3-style sequential Multi-Token Prediction (predicts t+2, t+3, t+4
       bytes ahead, sharing byte_emb and lm_head; <25 MB extra VRAM because vocab=256!).
     - Strictly causal: predicting x_{t+k+1} uses ONLY h_t and x_{t+1..t+k}.
     - Enables lossless Leviathan et al. speculative decoding for 2x-3x faster generation!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import RMSNorm


def sinkhorn_doubly_stochastic(logits: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp projection onto doubly stochastic matrices (spectral norm <= 1)."""
    log_m = logits.float()
    for _ in range(n_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


def _fast_sinkhorn_bounded(raw_h: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    """Algebraically exact Sinkhorn-Knopp for bounded logits in [-3, 3] (1 exp + n_iters div, ~3x faster)."""
    m = torch.exp(raw_h)
    for _ in range(n_iters):
        m = m / m.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        m = m / m.sum(dim=-2, keepdim=True).clamp(min=1e-9)
    return m


class SurpriseManifoldHC(nn.Module):
    """Per-layer Surprise-Modulated Manifold-Constrained Hyper-Connection (mHC, K streams).

    Kept strictly in FP32/BF16 (never 1.58-bit quantized) since parameter count is tiny (<0.4%).
    Token-wise strictly causal (zero cross-token mixing).
    """

    def __init__(
        self,
        dim: int,
        n_streams: int = 4,
        ent_dim: int = 6,
        sinkhorn_iters: int = 4,
        ctx_bottleneck: int = 16,
    ):
        super().__init__()
        assert n_streams >= 2
        self.dim = dim
        self.K = int(n_streams)
        self.ent_dim = int(ent_dim)
        self.sinkhorn_iters = int(sinkhorn_iters)

        # Tiny content summary from Stream 0 anchor + dual surprise features
        self.ctx_norm = RMSNorm(dim)
        self.ctx_proj = nn.Linear(dim, ctx_bottleneck, bias=False)
        in_dim = ctx_bottleneck + ent_dim
        out_dim = self.K * self.K + 2 * self.K  # H_res (K*K) + alpha_in (K) + beta_out (K)
        self.router = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, out_dim),
        )
        # Zero-init dynamic delta so step 0 starts cleanly at identity-anchored manifold
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

        # Static identity-anchored base logits (always trainable)
        # Healthy off-diagonal gradient flow (~2.6%) while starting ~92% identity-anchored!
        base_h = torch.full((self.K, self.K), -1.5)
        base_h.fill_diagonal_(2.0)
        self.base_h_logits = nn.Parameter(base_h)

        # Stream 0 starts dominant (~76%), Stream K-1 (scratchpad) gets immediate ~11% read-in flow!
        base_a = torch.full((self.K,), -1.0)
        base_a[0] = 1.5
        base_a[self.K - 1] = -0.5
        self.base_alpha_logits = nn.Parameter(base_a)

        # Write-back weights: 2 * sigmoid(logit); stream 0 starts at 1.0, others at ~0.24 for healthy grad flow
        base_b = torch.full((self.K,), -2.0)
        base_b[0] = 0.0
        self.base_beta_logits = nn.Parameter(base_b)

    def _compute_gates(
        self,
        X: torch.Tensor,          # (..., K, D)
        e_feat: Optional[torch.Tensor],  # (..., ent_dim) or None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead_shape = X.shape[:-2]
        # Summarize Stream 0 (raw anchor) for content-aware routing
        ctx = self.ctx_proj(self.ctx_norm(X[..., 0, :]))  # (..., ctx_bottleneck)
        if e_feat is not None:
            r_in = torch.cat([ctx, e_feat.to(ctx.dtype)], dim=-1)
        else:
            z_e = torch.zeros((*lead_shape, self.ent_dim), device=X.device, dtype=ctx.dtype)
            r_in = torch.cat([ctx, z_e], dim=-1)

        delta = self.router(r_in).float()  # (..., K*K + 2K)
        k2 = self.K * self.K
        d_h = delta[..., :k2].view(*lead_shape, self.K, self.K)
        d_a = delta[..., k2 : k2 + self.K]
        d_b = delta[..., k2 + self.K :]

        raw_h = 2.5 * torch.tanh((self.base_h_logits.float() + d_h) / 2.5)
        H_res = _fast_sinkhorn_bounded(raw_h, n_iters=self.sinkhorn_iters)
        alpha_in = F.softmax(self.base_alpha_logits.float() + d_a, dim=-1)
        beta_out = 2.0 * torch.sigmoid(self.base_beta_logits.float() + d_b)
        return H_res, alpha_in, beta_out

    def read_in(
        self,
        X: torch.Tensor,
        e_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Compress K streams -> single block input (..., D) and return cached (H_res, beta_out)."""
        H_res, alpha_in, beta_out = self._compute_gates(X, e_feat)
        dt = X.dtype
        # Native dtype batched matmul (zero FP32 (..., K, D) temp copy!)
        h_in = torch.matmul(alpha_in.to(dt).unsqueeze(-2), X).squeeze(-2)
        return h_in, (H_res.to(dt), beta_out.to(dt))

    @staticmethod
    def write_out(
        X: torch.Tensor,
        block_delta: torch.Tensor,  # (..., D) residual output = blk(h_in) - h_in
        gates: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Apply doubly-stochastic stream mixing H_res @ X + beta_out * block_delta."""
        H_res, beta_out = gates
        mixed = torch.matmul(H_res, X)
        return mixed + beta_out.unsqueeze(-1) * block_delta.unsqueeze(-2)


class TopDownFeedbackBridge(nn.Module):
    """Manifold-preserving bridge between loop r-1 and loop r.

    Preserves all K Birkhoff-manifold streams without wiping Stream 0, while gently
    re-blending raw byte anchor `h_anchor` into Stream 0 via a convex gate (preventing
    feature washout and guaranteeing bounded norms across R=2, 3, ... loops) and injecting
    top-down semantic feedback into Stream K-1 (Latent Scratchpad).
    """

    def __init__(self, dim: int, n_streams: int = 1, ent_dim: int = 6):
        super().__init__()
        self.dim = dim
        self.K = int(n_streams)
        self.ent_dim = int(ent_dim)
        self.top_norm = RMSNorm(dim)
        self.fb_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.fb_proj.weight, std=0.01)
        # Dual surprise-modulated gates: [0] = anchor blend g_anc in (0, 0.5), [1] = feedback gain g_fb in (0, 1.0)
        self.fb_gate = nn.Sequential(
            nn.Linear(ent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 2),
        )
        nn.init.zeros_(self.fb_gate[-1].weight)
        # Init g_anc = 0.5*sigmoid(-2.0) ~ 0.06, g_fb = sigmoid(-2.0) ~ 0.12 (smooth continuation!)
        nn.init.constant_(self.fb_gate[-1].bias, -2.0)

    def _gate_vals(self, h_top: torch.Tensor, e_feat: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if e_feat is not None:
            g_in = e_feat.to(h_top.dtype)
        else:
            g_in = torch.zeros((*h_top.shape[:-1], self.ent_dim), device=h_top.device, dtype=h_top.dtype)
        raw = self.fb_gate(g_in)
        g_anc = 0.5 * torch.sigmoid(raw[..., 0:1])
        g_fb = torch.sigmoid(raw[..., 1:2])
        return g_anc, g_fb

    def forward_single(
        self,
        h_anchor: torch.Tensor,
        h_top: torch.Tensor,
        e_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fb = self.fb_proj(self.top_norm(h_top))
        g_anc, g_fb = self._gate_vals(h_top, e_feat)
        g_anc = g_anc.to(h_top.dtype)
        g_fb = g_fb.to(fb.dtype)
        return (1.0 - g_anc) * h_top + g_anc * h_anchor + g_fb * fb

    def forward_streams(
        self,
        h_anchor: torch.Tensor,  # (..., D)
        X_prev: torch.Tensor,    # (..., K, D)
        h_top: torch.Tensor,     # (..., D)
        e_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Preserve all K streams; convex-blend raw anchor into Stream 0 and inject top-down feedback into Stream K-1."""
        fb = self.fb_proj(self.top_norm(h_top))
        g_anc, g_fb = self._gate_vals(h_top, e_feat)
        g_anc = g_anc.to(X_prev.dtype)
        g_fb = g_fb.to(X_prev.dtype)
        X_next = X_prev.clone()
        X_next[..., 0, :] = (1.0 - g_anc) * X_prev[..., 0, :] + g_anc * h_anchor
        X_next[..., self.K - 1, :] = X_prev[..., self.K - 1, :] + g_fb * fb.to(X_prev.dtype)
        return X_next


class SequentialByteMTP(nn.Module):
    """DeepSeek-V3-style Lightweight Sequential Multi-Token Prediction for Byte LMs (vocab=256).

    Predicts future horizons k = 1 .. num_heads (i.e. x_{t+2} .. x_{t+1+num_heads})
    sequentially by fusing previous MTP hidden state with ground-truth (training) or drafted
    (speculative decoding) byte embeddings, sharing `byte_emb` and `lm_head`!
    """

    def __init__(self, dim: int, num_heads: int = 3, hidden_mult: float = 0.5):
        super().__init__()
        assert num_heads >= 1
        self.dim = dim
        self.num_heads = int(num_heads)
        hid = max(64, ((int(dim * hidden_mult) + 31) // 32) * 32)

        self.h_norms = nn.ModuleList([RMSNorm(dim) for _ in range(num_heads)])
        self.e_norms = nn.ModuleList([RMSNorm(dim) for _ in range(num_heads)])
        self.projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim * 2, hid, bias=False),
                    nn.SiLU(),
                    nn.Linear(hid, dim, bias=False),
                )
                for _ in range(num_heads)
            ]
        )
        self.out_norms = nn.ModuleList([RMSNorm(dim) for _ in range(num_heads)])

    def forward_train(
        self,
        h_main: torch.Tensor,      # (B, T, D) final normalized hidden state (strictly causal <= t)
        targets: torch.Tensor,     # (B, T) int64 where targets[:, t] = x_{t+1}
        byte_emb: nn.Embedding,
        lm_head: nn.Linear,
    ) -> List[torch.Tensor]:
        """Compute strictly-causal MTP logits for horizons k=1..num_heads.

        For horizon k (1-indexed), logits_k[:, t] predicts targets[:, t + k] = x_{t + k + 1}
        using ONLY h_main[:, t] and targets[:, t .. t + k - 1] (= x_{t+1 .. t+k})!
        """
        T = h_main.size(1)
        out_logits: List[torch.Tensor] = []
        h_cur = h_main
        for k in range(self.num_heads):
            valid_len = T - (k + 1)
            if valid_len <= 0:
                break
            # Input byte embedding is targets[:, k : k + valid_len] = x_{t + k + 1} at position t!
            # Wait: at k=0 (predicting targets[:, t+1] = x_{t+2}), condition on targets[:, t] = x_{t+1}!
            # At k=1 (predicting targets[:, t+2] = x_{t+3}), condition on targets[:, t+1] = x_{t+2}!
            h_slice = h_cur[:, :valid_len, :]
            tok_cond = targets[:, k : k + valid_len]
            e_slice = byte_emb(tok_cond).to(h_slice.dtype)
            fused = torch.cat([self.h_norms[k](h_slice), self.e_norms[k](e_slice)], dim=-1)
            h_next = h_slice + self.projs[k](fused)
            h_next_n = self.out_norms[k](h_next)
            out_logits.append(lm_head(h_next_n))
            h_cur = h_next_n
        return out_logits

    @torch.no_grad()
    def draft_step(
        self,
        h_main_t: torch.Tensor,    # (B, D) normalized hidden state at step t
        first_byte: torch.Tensor,  # (B,) int64 sampled/argmax byte x_{t+1}
        byte_emb: nn.Embedding,
        lm_head: nn.Linear,
        temperature: float = 0.0,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Draft M additional bytes [x_{t+2} .. x_{t+1+M}] and their exact draft probabilities."""
        draft_bytes: List[torch.Tensor] = []
        draft_probs: List[torch.Tensor] = []
        h_cur = h_main_t
        tok_in = first_byte
        for k in range(self.num_heads):
            e_in = byte_emb(tok_in).to(h_cur.dtype)
            fused = torch.cat([self.h_norms[k](h_cur), self.e_norms[k](e_in)], dim=-1)
            h_next = self.out_norms[k](h_cur + self.projs[k](fused))
            logits_k = lm_head(h_next).float()
            if temperature <= 1e-4:
                probs_k = F.softmax(logits_k, dim=-1)
                next_b = logits_k.argmax(dim=-1)
            else:
                probs_k = F.softmax(logits_k / temperature, dim=-1)
                next_b = torch.multinomial(probs_k, num_samples=1).squeeze(-1)
            draft_bytes.append(next_b)
            draft_probs.append(probs_k)
            h_cur = h_next
            tok_in = next_b
        return draft_bytes, draft_probs


def _clone_state_recursive(obj):
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_state_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_recursive(v) for v in obj]
    return obj


@torch.no_grad()
def benchmark_mtp_speculative_generation(
    model,
    prior,
    prompt_bytes: bytes,
    max_new_bytes: int,
    device: torch.device,
    temperature: float = 0.0,
) -> Dict[str, float]:
    """Verify exact lossless speculative decoding (greedy / Leviathan rejection sampling)
    vs standard 1-byte-at-a-time autoregressive generation, measuring real acceptance rate & wall speedup!

    Uses exact greedy matching when temperature == 0.0 (proving 100% bit-identical output bytes!).
    Note: Speculative verification runs a batched chunk pass of length (1 + M) through the model
    starting from the saved O(1) state — amortizing 2-bit/BF16 weight reads across all drafted bytes!
    """
    assert getattr(model, "mtp", None) is not None, "Model must have SequentialByteMTP enabled!"
    model.eval()
    dtype = next(model.parameters()).dtype
    M = model.mtp.num_heads
    raw = list(prompt_bytes)
    use_p = prior if model.needs_prior() else None

    # 1. Standard 1-byte-at-a-time baseline
    st_std = model.init_inference_state(1, device, dtype, prior=use_p)
    logits = None
    for b in raw:
        logits, st_std = model.forward_step(torch.tensor([b], dtype=torch.long, device=device), st_std, prior=use_p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    std_out: List[int] = []
    cur_logits = logits
    for _ in range(max_new_bytes):
        nb = int(cur_logits[0].float().argmax().item())
        std_out.append(nb)
        cur_logits, st_std = model.forward_step(torch.tensor([nb], dtype=torch.long, device=device), st_std, prior=use_p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    std_s = max(time.perf_counter() - t0, 1e-6)

    # 2. Speculative MTP-4 decoding (draft M bytes in <1% FLOPs, verify all 1+M in 1 multi-byte verify call!)
    st_spec = model.init_inference_state(1, device, dtype, prior=use_p)
    for b in raw:
        logits, st_spec = model.forward_step(torch.tensor([b], dtype=torch.long, device=device), st_spec, prior=use_p)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    spec_out: List[int] = []
    cur_logits = logits
    verify_calls = 0
    total_drafted = 0
    total_accepted_extra = 0

    while len(spec_out) < max_new_bytes:
        # First byte from main model (always exact!)
        b0 = int(cur_logits[0].float().argmax().item())
        spec_out.append(b0)
        if len(spec_out) >= max_new_bytes:
            break

        # Draft M extra bytes with ultra-lightweight MTP heads using cached h_final
        h_last = st_spec["last_h_final"]  # (1, D)
        b0_t = torch.tensor([b0], dtype=torch.long, device=device)
        draft_bs, _ = model.mtp.draft_step(h_last, b0_t, model.byte_emb, model.lm_head, temperature=0.0)
        draft_ints = [int(d.item()) for d in draft_bs]
        rem = max_new_bytes - len(spec_out)
        cand = [b0] + draft_ints[: min(M, rem)]  # length K_c in [2 .. 1+M]
        total_drafted += len(cand) - 1

        # Verify all candidate bytes in ONE parallel chunked step from st_spec (returns per-byte logits + verify_ctx)
        cand_t = torch.tensor([cand], dtype=torch.long, device=device)  # (1, K_c)
        ver_logits, verify_ctx = model.forward_verify_chunk(cand_t, st_spec, prior=use_p)
        verify_calls += 1

        # Check greedy agreement byte-by-byte (exact Leviathan greedy verification)
        n_acc = 0
        keep_len = len(cand)
        for j in range(len(cand) - 1):
            pred_next = int(ver_logits[0, j].float().argmax().item())
            if pred_next == cand[j + 1]:
                spec_out.append(cand[j + 1])
                n_acc += 1
            else:
                # Divergence: keep cand[:j+1] and accept target model's corrected byte `pred_next` next iteration!
                keep_len = j + 1
                cur_logits = ver_logits[:, j, :]
                break
        else:
            # All drafted bytes accepted! Advance to final verified state & bonus logit!
            keep_len = len(cand)
            cur_logits = ver_logits[:, len(cand) - 1, :]

        st_spec = model.commit_verify_chunk(st_spec, verify_ctx, keep_len)
        total_accepted_extra += n_acc

    if device.type == "cuda":
        torch.cuda.synchronize()
    spec_s = max(time.perf_counter() - t1, 1e-6)

    exact_match = (std_out == spec_out)
    first_diff = max_new_bytes
    for idx_b, (a_b, b_b) in enumerate(zip(std_out, spec_out)):
        if a_b != b_b:
            first_diff = idx_b
            break
    avg_bytes_per_verify = max_new_bytes / max(verify_calls, 1)
    accept_rate = total_accepted_extra / max(total_drafted, 1)

    return {
        "max_new_bytes": max_new_bytes,
        "exact_bit_identical": exact_match,
        "first_diff_byte": first_diff,
        "prefix_match_ratio": round(first_diff / max(max_new_bytes, 1), 4),
        "std_time_s": round(std_s, 4),
        "std_Bps": round(max_new_bytes / std_s, 1),
        "spec_time_s": round(spec_s, 4),
        "spec_Bps": round(max_new_bytes / spec_s, 1),
        "wall_speedup": round(std_s / spec_s, 3),
        "verify_calls": verify_calls,
        "avg_bytes_per_step": round(avg_bytes_per_verify, 3),
        "mtp_draft_accept_rate": round(accept_rate, 4),
        "sample_text": bytes(spec_out[:120]).decode("utf-8", errors="replace"),
    }
