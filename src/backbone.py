"""Sequence backbones (V1-V4):
  1. ChunkwiseGatedLinearAttention (exact O(1)-memory linear recurrence, chunkwise parallel training)
  2. True O(1) streaming step() inference for GatedLinearMixer, LinearSSMBlock, and CausalSelfAttention (KV-cache)
  3. V4 fixes: single_norm BitLinear (no double RMSNorm conflict with EntropyFiLM) + continuous-time delta_t decay
  4. Standard RoPE Causal Self-Attention (with optional EntropyFiLM for fair B0 + Anti-Shadowing control)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import RMSNorm, make_linear


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal depthwise 1D convolution (left-padded by kernel_size - 1)."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, groups=dim, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        xt = x.transpose(1, 2)  # (B, D, L)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        out = self.conv(xt)
        return out.transpose(1, 2)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.dim, self.kernel_size - 1), device=device, dtype=dtype)

    def step(self, x_t: torch.Tensor, conv_buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1) single-step causal depthwise conv.

        x_t: (B, D), conv_buf: (B, D, K-1) -> out_t: (B, D), new_buf: (B, D, K-1).
        """
        window = torch.cat([conv_buf.to(x_t.dtype), x_t.unsqueeze(-1)], dim=-1)  # (B, D, K)
        w = self.conv.weight.squeeze(1).to(x_t.dtype)  # (D, K)
        out = (window * w.unsqueeze(0)).sum(dim=-1)
        if self.conv.bias is not None:
            out = out + self.conv.bias.to(x_t.dtype)
        new_buf = window[:, :, 1:].detach()
        return out, new_buf


class EntropyFiLM(nn.Module):
    """Per-layer FiLM modulation conditioned on causal statistical entropy features e_t.

    Zero-initialized at output so training starts cleanly from identity (gamma=0, beta=0).
    """

    def __init__(self, dim: int, ent_dim: int = 3, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ent_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, e_feat: torch.Tensor) -> torch.Tensor:
        gb = self.net(e_feat.to(h.dtype))
        gamma, beta = gb.chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block supporting standard Linear or 1.58-bit BitLinear.

    When single_norm=True (V4 fix), gate_proj and up_proj skip redundant internal RMSNorm
    because the enclosing block already applied RMSNorm -> EntropyFiLM; down_proj keeps
    pre_norm=True since silu(gate)*up is unnormalized (per BitNet b1.58).
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        use_bitlinear: bool = False,
        single_norm: bool = False,
    ):
        super().__init__()
        in_pn = not single_norm
        self.gate_proj = make_linear(dim, hidden_dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=in_pn)
        self.up_proj = make_linear(dim, hidden_dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=in_pn)
        self.down_proj = make_linear(hidden_dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def chunkwise_gated_linear_attn(
    q: torch.Tensor,          # (B, H, L, d)
    k: torch.Tensor,          # (B, H, L, d)
    v: torch.Tensor,          # (B, H, L, d)
    log_alpha: torch.Tensor,  # (B, H, L), <= 0
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunkwise parallel computation of:
        S_t = exp(log_alpha_t) * S_{t-1} + k_t @ v_t^T
        y_t = q_t^T @ S_t
    Returns y of shape (B, H, L, d) in q.dtype.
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

    L_pad = q.size(2)
    N_c = L_pad // C

    q_c = q.float().view(B, H, N_c, C, d)
    k_c = k.float().view(B, H, N_c, C, d)
    v_c = v.float().view(B, H, N_c, C, d)
    a_c = log_alpha.float().view(B, H, N_c, C)

    g = torch.cumsum(a_c, dim=-1)  # (B, H, N_c, C), <= 0

    tril = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool))
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    decay_mask = torch.where(tril, torch.exp(diff), torch.zeros_like(diff))
    attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mask  # (B, H, N_c, C, C)
    y_intra = torch.matmul(attn, v_c)  # (B, H, N_c, C, d)

    g_last = g[..., -1]  # (B, H, N_c)
    q_decay = torch.exp(g.clamp(min=-30.0, max=0.0))  # (B, H, N_c, C)
    k_decay = torch.exp((g_last.unsqueeze(-1) - g).clamp(min=-30.0, max=0.0))
    k_scaled = k_c * k_decay.unsqueeze(-1)
    delta_S = torch.matmul(k_scaled.transpose(-1, -2), v_c)  # (B, H, N_c, d, d)
    chunk_decay = torch.exp(g_last.clamp(min=-30.0, max=0.0)).unsqueeze(-1).unsqueeze(-1)

    S = torch.zeros(B, H, d, d, device=q.device, dtype=torch.float32)
    y_inter_chunks = []
    for c in range(N_c):
        q_step = q_c[:, :, c] * q_decay[:, :, c].unsqueeze(-1)
        y_inter_chunks.append(torch.matmul(q_step, S))
        S = chunk_decay[:, :, c] * S + delta_S[:, :, c]

    y_inter = torch.stack(y_inter_chunks, dim=2)
    y = (y_intra + y_inter).reshape(B, H, L_pad, d)[:, :, :L, :]
    return y.to(orig_dtype)


class GatedLinearMixer(nn.Module):
    """Multi-head Gated Linear Recurrence with optional Entropy Gate Modulation & continuous delta_t decay."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        use_bitlinear: bool = False,
        use_entropy_film: bool = False,
        ent_dim: int = 3,
        chunk_size: int = 64,
        single_norm: bool = False,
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
        # V4 single_norm: share 1 RMSNorm after short_conv instead of 3 redundant norms inside q/k/v,
        # and drop redundant pre_norm on g_proj (follows block norm+FiLM) and o_proj (follows out_norm).
        self.conv_norm = RMSNorm(dim) if (single_norm and use_bitlinear) else nn.Identity()
        pn = not single_norm
        self.q_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.k_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.v_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.g_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)
        self.o_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False, pre_norm=pn)

        self.decay_proj = nn.Linear(dim, n_heads, bias=True)
        self.write_proj = nn.Linear(dim, n_heads, bias=True)
        with torch.no_grad():
            rates = torch.logspace(math.log10(0.02), math.log10(1.2), n_heads)
            inv_sp = torch.log(torch.expm1(rates).clamp(min=1e-4))
            self.decay_proj.bias.copy_(inv_sp)
            nn.init.zeros_(self.write_proj.bias)

        if use_entropy_film:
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

        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        decay_logits = self.decay_proj(h_raw)
        write_logits = self.write_proj(h_raw)
        if self.ent_gate_proj is not None and e_feat is not None:
            ent_mod = self.ent_gate_proj(e_feat.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            write_logits = write_logits + w_mod

        log_alpha = -F.softplus(decay_logits.float())  # (B, L, H) <= 0
        if delta_t is not None:
            # Exact continuous-time exponential decay across skipped MoD steps: alpha^(delta_t)
            log_alpha = log_alpha * delta_t.float().clamp(min=1.0).unsqueeze(-1)

        beta = torch.sigmoid(write_logits).unsqueeze(-1)  # (B, L, H, 1)
        k = k * beta

        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        la_t = log_alpha.transpose(1, 2)

        y = chunkwise_gated_linear_attn(q_t, k_t, v_t, la_t, chunk_size=self.chunk_size)
        y = self.out_norm(y.transpose(1, 2)).reshape(B, L, D)
        return self.o_proj(y * g_out)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        return {
            "conv_buf": self.short_conv.init_state(batch_size, device, dtype),
            "S": torch.zeros((batch_size, self.n_heads, self.head_dim, self.head_dim), device=device, dtype=torch.float32),
        }

    def step(
        self,
        x_t: torch.Tensor,  # (B, D)
        state: Dict[str, torch.Tensor],
        e_feat_t: Optional[torch.Tensor] = None,  # (B, ent_dim)
        delta_t: Optional[torch.Tensor] = None,   # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """True O(1)-memory single-step recurrence matching forward() within float precision."""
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

        decay_logits = self.decay_proj(h_raw)  # (B, H)
        write_logits = self.write_proj(h_raw)  # (B, H)
        if self.ent_gate_proj is not None and e_feat_t is not None:
            ent_mod = self.ent_gate_proj(e_feat_t.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            write_logits = write_logits + w_mod

        log_alpha = -F.softplus(decay_logits.float())  # (B, H) <= 0
        if delta_t is not None:
            log_alpha = log_alpha * delta_t.float().clamp(min=1.0).unsqueeze(-1)

        beta = torch.sigmoid(write_logits).unsqueeze(-1)  # (B, H, 1)
        k = k * beta

        alpha = torch.exp(log_alpha.clamp(min=-30.0, max=0.0)).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        S = alpha * state["S"] + torch.einsum("bhd,bhv->bhdv", k.float(), v.float())
        y = torch.einsum("bhd,bhdv->bhv", q.float(), S).to(x_t.dtype)

        y = self.out_norm(y).reshape(B, D)
        out = self.o_proj(y * g_out)
        state["conv_buf"] = new_buf
        state["S"] = S.detach()
        return out, state


class LinearSSMBlock(nn.Module):
    """Pre-Norm Linear SSM Block with optional per-layer EntropyFiLM & V4 single_norm / delta_t."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_hidden: int,
        use_bitlinear: bool = False,
        use_entropy_film: bool = False,
        ent_dim: int = 3,
        chunk_size: int = 64,
        single_norm: bool = False,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.mixer = GatedLinearMixer(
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


# ---------------------------------------------------------------------------
# Modern LLaMA-style RoPE Causal Self-Attention Block (Gold Baseline B0 + KV-Cache)
# ---------------------------------------------------------------------------

def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, SDPA (FlashAttention), optional short_conv, and exact KV-cache step()."""

    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 2048, use_short_conv: bool = False):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.short_conv = CausalDepthwiseConv1d(dim, kernel_size=4) if use_short_conv else None
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_rope_cache(max_seq_len, inv_freq.device)

    def _build_rope_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def _ensure_rope(self, need_len: int, device: torch.device) -> None:
        if self.cos_cached.size(2) < need_len:
            new_len = max(need_len, self.cos_cached.size(2) * 2)
            self._build_rope_cache(new_len, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim
        if self.short_conv is not None:
            x = F.silu(self.short_conv(x))
        self._ensure_rope(L, x.device)
        qkv = self.qkv(x).view(B, L, 3, H, dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos = self.cos_cached[:, :, :L, :].to(q.dtype)
        sin = self.sin_cached[:, :, :L, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(y)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, Optional[torch.Tensor]]:
        return {
            "k_cache": None,
            "v_cache": None,
            "pos": 0,
            "conv_buf": self.short_conv.init_state(batch_size, device, dtype) if self.short_conv is not None else None,
        }

    def step(
        self,
        x_t: torch.Tensor,  # (B, D)
        state: Dict[str, Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Autoregressive single-step attention with growing O(N) KV-cache."""
        B, D = x_t.shape
        H, dh = self.n_heads, self.head_dim
        if self.short_conv is not None:
            conv_out, new_buf = self.short_conv.step(x_t, state["conv_buf"])
            x_t = F.silu(conv_out)
            state["conv_buf"] = new_buf
        pos = int(state["pos"])
        self._ensure_rope(pos + 1, x_t.device)

        qkv = self.qkv(x_t).view(B, 1, 3, H, dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, 1, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos = self.cos_cached[:, :, pos : pos + 1, :].to(q.dtype)
        sin = self.sin_cached[:, :, pos : pos + 1, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if state["k_cache"] is None:
            k_all, v_all = k, v
        else:
            k_all = torch.cat([state["k_cache"], k], dim=2)
            v_all = torch.cat([state["v_cache"], v], dim=2)

        y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, D)
        state["k_cache"] = k_all.detach()
        state["v_cache"] = v_all.detach()
        state["pos"] = pos + 1
        return self.o_proj(y), state


class TransformerBlock(nn.Module):
    """Standard Pre-Norm RoPE + SwiGLU Transformer block with optional EntropyFiLM & KV-cache step()."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_hidden: int,
        max_seq_len: int = 2048,
        use_entropy_film: bool = False,
        ent_dim: int = 3,
        use_short_conv: bool = False,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, max_seq_len=max_seq_len, use_short_conv=use_short_conv)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_hidden, use_bitlinear=False)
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
        x = x + self.attn(h)

        h2 = self.norm2(x)
        if self.film2 is not None and e_feat is not None:
            h2 = self.film2(h2, e_feat)
        x = x + self.ffn(h2)
        return x

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, Optional[torch.Tensor]]:
        return self.attn.init_state(batch_size, device, dtype)

    def step(
        self,
        x_t: torch.Tensor,
        state: Dict[str, Optional[torch.Tensor]],
        e_feat_t: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        h = self.norm1(x_t)
        if self.film1 is not None and e_feat_t is not None:
            h = self.film1(h, e_feat_t)
        attn_out, state = self.attn.step(h, state)
        x_t = x_t + attn_out

        h2 = self.norm2(x_t)
        if self.film2 is not None and e_feat_t is not None:
            h2 = self.film2(h2, e_feat_t)
        x_t = x_t + self.ffn(h2)
        return x_t, state
