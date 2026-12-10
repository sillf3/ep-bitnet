"""Drop-in GPU Acceleration Wrapper & CUDA Graphs Streaming Runner for EP-BitNet V5-Hippocampus.

Provides:
  1. `TritonRMSNorm`: Single-kernel SRAM forward + fused backward RMSNorm.
  2. `accelerate_v5_model(model, mode="train"|"infer", ...)`:
       Non-invasively upgrades any `EPBitNetModel` (without modifying `src/`) to use:
       - SRAM-resident Triton Chunkwise Gated Delta (`6x-13.5x` faster, `-69%` Delta VRAM)
       - Fused Triton `RMSNorm` + `BitLinear` STE (training) or Real 2-bit Packed `W2A8` with
         horizontal QKV (`384->1152`) & Gate+Up (`384->2048`) fusion (inference)
  3. `V5CUDAGraphRunner`:
       Captures the ENTIRE autoregressive byte step — branchless GPU Static Prior +
       Triton-fused OnlineEpisodicPrior + 6-layer SurpriseGatedDelta + W2A8/BF16 + OOD Gate —
       into ONE static `torch.cuda.CUDAGraph` (zero Python overhead, zero dynamic allocations,
       supports B=1..256!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from src.bitlinear import BitLinear, RMSNorm
from src.hippocampus import OnlineEpisodicPrior, SurpriseGatedDeltaMixer
from src.prior import _INT32_SHIFT, _LOGP_SCALE

from .bitlinear_triton import (
    TritonBitLinearInfer,
    TritonBitLinearTrain,
    TritonFusedMultiBitLinearInfer,
    _rms_norm_bwd_dx_kernel,
)
from .delta_triton import triton_chunkwise_gated_delta_rule

LN2 = math.log(2.0)


# ===========================================================================
# 1. Fused Triton RMSNorm (Forward + Exact Backward)
# ===========================================================================

@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr,
    stride_x, stride_y,
    K, eps,
    SAVE_RSTD: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        M = x_2d.shape[0]
        BLOCK_K = triton.next_power_of_2(K)
        y = torch.empty_like(x_2d)
        need_bwd = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32) if need_bwd else torch.empty((1,), device=x.device, dtype=torch.float32)
        num_warps = 4 if BLOCK_K <= 1024 else 8
        _rms_norm_fwd_kernel[(M,)](
            x_2d, weight, y, rstd,
            x_2d.stride(0), y.stride(0),
            K, eps, SAVE_RSTD=need_bwd, BLOCK_K=BLOCK_K, num_warps=num_warps,
        )
        if need_bwd:
            ctx.save_for_backward(x_2d, weight, rstd)
            ctx.orig_shape = orig_shape
            ctx.K = K
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        K = ctx.K
        dy_2d = grad_output.reshape(-1, K).contiguous()
        M = x_2d.shape[0]
        BLOCK_K = triton.next_power_of_2(K)
        dx = torch.empty_like(x_2d)
        group_size = max(1, min(64, (M + 127) // 128))
        n_groups = (M + group_size - 1) // group_size
        dw_partial = torch.empty((n_groups, K), device=x_2d.device, dtype=torch.float32)
        num_warps = 4 if BLOCK_K <= 1024 else 8
        _rms_norm_bwd_dx_kernel[(n_groups,)](
            dy_2d, x_2d, weight, rstd, dx, dw_partial,
            dy_2d.stride(0), x_2d.stride(0), dx.stride(0),
            M, K, GROUP_SIZE=group_size, BLOCK_K=BLOCK_K, num_warps=num_warps,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), dw, None


class TritonRMSNorm(nn.Module):
    """Drop-in single-kernel Triton replacement for src.bitlinear.RMSNorm."""

    def __init__(self, orig_norm: RMSNorm):
        super().__init__()
        self.eps = orig_norm.eps
        self.weight = orig_norm.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            return _TritonRMSNormFn.apply(x, self.weight, self.eps)
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


# ===========================================================================
# 2. Drop-In V5 Model Accelerator (Training & Real 2-Bit Packed Inference)
# ===========================================================================

def _make_triton_delta_forward(mixer: SurpriseGatedDeltaMixer, dot_precision: str = "tf32", fused_qkv: bool = False):
    """Bind accelerated forward() method onto an existing SurpriseGatedDeltaMixer."""
    def forward(
        x: torch.Tensor,
        e_feat: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = mixer.n_heads, mixer.head_dim

        h_raw = F.silu(mixer.short_conv(x))
        h = mixer.conv_norm(h_raw)
        if fused_qkv and hasattr(mixer, "_fused_qkv") and mixer._fused_qkv is not None:
            q_raw, k_raw, v_raw = mixer._fused_qkv(h)
            q = F.silu(q_raw).view(B, L, H, dh)
            k = F.silu(k_raw).view(B, L, H, dh)
            v = v_raw.view(B, L, H, dh)
        else:
            q = F.silu(mixer.q_proj(h)).view(B, L, H, dh)
            k = F.silu(mixer.k_proj(h)).view(B, L, H, dh)
            v = mixer.v_proj(h).view(B, L, H, dh)
        g_out = torch.sigmoid(mixer.g_proj(x))

        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        decay_logits = mixer.decay_proj(h_raw)
        eta_logits = mixer.eta_proj(h_raw)
        if mixer.ent_gate_proj is not None and e_feat is not None:
            ent_mod = mixer.ent_gate_proj(e_feat.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            eta_logits = eta_logits + w_mod

        log_alpha = -F.softplus(decay_logits.float())
        if delta_t is not None:
            log_alpha = log_alpha * delta_t.float().clamp(min=1.0).unsqueeze(-1)
        eta = torch.sigmoid(eta_logits.float())

        if x.is_cuda and dh <= 128:
            y = triton_chunkwise_gated_delta_rule(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                log_alpha.transpose(1, 2),
                eta.transpose(1, 2),
                chunk_size=mixer.chunk_size,
                dot_precision=dot_precision,
            )
        else:
            from src.hippocampus import chunkwise_gated_delta_rule
            y = chunkwise_gated_delta_rule(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                log_alpha.transpose(1, 2),
                eta.transpose(1, 2),
                chunk_size=mixer.chunk_size,
            )
        y = mixer.out_norm(y.transpose(1, 2)).reshape(B, L, D)
        return mixer.o_proj(y * g_out)

    return forward


# ===========================================================================
# 2.5 Fused Single-Step Gated Delta Recurrence Kernel (In-Place SRAM S Update)
# ===========================================================================

@triton.jit
def _delta_step_fused_kernel(
    q_raw_ptr, k_raw_ptr, v_ptr, g_raw_ptr,
    decay_logit_ptr, eta_logit_ptr,
    out_norm_w_ptr,
    S_ptr,
    out_ptr,
    stride_q_b, stride_q_h, stride_q_d,
    stride_g_b, stride_g_h, stride_g_d,
    stride_o_b, stride_o_h, stride_o_d,
    stride_l_b, stride_l_h,
    stride_S_b, stride_S_h, stride_S_d1, stride_S_d2,
    out_norm_eps,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """Fuses SiLU(q,k) + L2-norm + softplus/sigmoid gates + in-place S (D x D) Delta update
    + RMSNorm(out) * sigmoid(g_raw) into ONE ~5 us SRAM kernel (eliminates 18 PyTorch ops/layer!).
    """
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, BD)
    mask_d = offs_d < D

    q_off = b * stride_q_b + h * stride_q_h + offs_d * stride_q_d
    g_off = b * stride_g_b + h * stride_g_h + offs_d * stride_g_d
    o_off = b * stride_o_b + h * stride_o_h + offs_d * stride_o_d
    qr = tl.load(q_raw_ptr + q_off, mask=mask_d, other=0.0).to(tl.float32)
    kr = tl.load(k_raw_ptr + q_off, mask=mask_d, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + q_off, mask=mask_d, other=0.0).to(tl.float32)
    gr = tl.load(g_raw_ptr + g_off, mask=mask_d, other=0.0).to(tl.float32)

    # SiLU on q, k + strict L2 normalize matching F.normalize(F.silu(...).float(), p=2, dim=-1)
    q_silu = qr * tl.sigmoid(qr)
    k_silu = kr * tl.sigmoid(kr)
    q = q_silu / tl.maximum(tl.sqrt(tl.sum(q_silu * q_silu, axis=0)), 1e-12)
    k = k_silu / tl.maximum(tl.sqrt(tl.sum(k_silu * k_silu, axis=0)), 1e-12)

    # Gates: log_alpha = -softplus(decay_logit), alpha = exp(clamp(log_alpha, -30, 0)), eta = sigmoid(eta_logit)
    dl = tl.load(decay_logit_ptr + b * stride_l_b + h * stride_l_h).to(tl.float32)
    el = tl.load(eta_logit_ptr + b * stride_l_b + h * stride_l_h).to(tl.float32)
    # Numerically stable softplus(dl) = max(dl, 0) + log(1 + exp(-|dl|))
    sp = tl.maximum(dl, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(dl)))
    log_a = tl.maximum(tl.minimum(-sp, 0.0), -30.0)
    alpha = tl.exp(log_a)
    eta = tl.sigmoid(el)

    # Load S (BD, BD) ONCE into SRAM registers
    S_offs = b * stride_S_b + h * stride_S_h + offs_d[:, None] * stride_S_d1 + offs_d[None, :] * stride_S_d2
    S_mask = mask_d[:, None] & mask_d[None, :]
    S = tl.load(S_ptr + S_offs, mask=S_mask, other=0.0).to(tl.float32)

    S_dec = alpha * S
    v_pred = tl.sum(k[:, None] * S_dec, axis=0)
    u = eta * (v - v_pred)
    S_new = S_dec + k[:, None] * u[None, :]
    tl.store(S_ptr + S_offs, S_new, mask=S_mask)

    y = tl.sum(q[:, None] * S_new, axis=0)

    # Fused per-head RMSNorm + sigmoid(g_raw) gate
    var = tl.sum(y * y, axis=0) / D
    rstd = tl.rsqrt(var + out_norm_eps)
    nw = tl.load(out_norm_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    y_out = (y * rstd * nw) * tl.sigmoid(gr)
    tl.store(out_ptr + o_off, y_out.to(out_ptr.dtype.element_ty), mask=mask_d)


def _make_fused_qkv_step(mixer: SurpriseGatedDeltaMixer):
    """Bind horizontally-fused QKV + fused SRAM Gated Delta step() onto an inference mixer."""
    def step(
        x_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        e_feat_t: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, D = x_t.shape
        H, dh = mixer.n_heads, mixer.head_dim

        conv_out, new_buf = mixer.short_conv.step(x_t, state["conv_buf"])
        h_raw = F.silu(conv_out)
        h = mixer.conv_norm(h_raw)

        q_raw, k_raw, v_raw = mixer._fused_qkv(h)
        g_raw = mixer.g_proj(x_t)

        decay_logits = mixer.decay_proj(h_raw)
        eta_logits = mixer.eta_proj(h_raw)
        if mixer.ent_gate_proj is not None and e_feat_t is not None:
            ent_mod = mixer.ent_gate_proj(e_feat_t.to(h_raw.dtype))
            d_mod, w_mod = ent_mod.chunk(2, dim=-1)
            decay_logits = decay_logits + d_mod
            eta_logits = eta_logits + w_mod

        if x_t.is_cuda and delta_t is None and dh <= 128:
            q3 = q_raw.view(B, H, dh)
            k3 = k_raw.view(B, H, dh)
            v3 = v_raw.view(B, H, dh)
            g3 = g_raw.view(B, H, dh)
            S = state["S"]  # updated IN-PLACE!
            yg = torch.empty((B, H, dh), device=x_t.device, dtype=x_t.dtype)
            BD = triton.next_power_of_2(dh)
            _delta_step_fused_kernel[(B, H)](
                q3, k3, v3, g3,
                decay_logits, eta_logits,
                mixer.out_norm.weight,
                S, yg,
                q3.stride(0), q3.stride(1), q3.stride(2),
                g3.stride(0), g3.stride(1), g3.stride(2),
                yg.stride(0), yg.stride(1), yg.stride(2),
                decay_logits.stride(0), decay_logits.stride(1),
                S.stride(0), S.stride(1), S.stride(2), S.stride(3),
                mixer.out_norm.eps,
                D=dh, BD=BD, num_warps=4,
            )
            out = mixer.o_proj(yg.reshape(B, D))
            state["conv_buf"] = new_buf
            return out, state

        q = F.normalize(F.silu(q_raw).view(B, H, dh).float(), p=2, dim=-1).to(x_t.dtype)
        k = F.normalize(F.silu(k_raw).view(B, H, dh).float(), p=2, dim=-1).to(x_t.dtype)
        v = v_raw.view(B, H, dh)
        g_out = torch.sigmoid(g_raw)
        log_alpha = -F.softplus(decay_logits.float())
        if delta_t is not None:
            log_alpha = log_alpha * delta_t.float().clamp(min=1.0).unsqueeze(-1)
        alpha = torch.exp(log_alpha.clamp(min=-30.0, max=0.0))
        eta = torch.sigmoid(eta_logits.float())

        S_dec = alpha.unsqueeze(-1).unsqueeze(-1) * state["S"]
        k_f = k.float()
        v_f = v.float()
        v_pred = torch.einsum("bhd,bhdv->bhv", k_f, S_dec)
        u = eta.unsqueeze(-1) * (v_f - v_pred)
        S = S_dec + torch.einsum("bhd,bhv->bhdv", k_f, u)
        y = torch.einsum("bhd,bhdv->bhv", q.float(), S).to(x_t.dtype)

        y = mixer.out_norm(y).reshape(B, D)
        out = mixer.o_proj(y * g_out)
        state["conv_buf"] = new_buf
        state["S"] = S.detach()
        return out, state

    return step


def _make_fused_gate_up_forward(ffn: nn.Module):
    def forward(x: torch.Tensor) -> torch.Tensor:
        g, u = ffn._fused_gate_up(x)
        return ffn.down_proj(F.silu(g) * u)
    return forward


def _replace_rmsnorms(module: nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, RMSNorm):
            setattr(module, name, TritonRMSNorm(child))
            count += 1
        elif not isinstance(child, (TritonBitLinearTrain, TritonBitLinearInfer)):
            count += _replace_rmsnorms(child)
    return count


def _replace_bitlinears(module: nn.Module, mode: str) -> Tuple[int, int, int]:
    """Replace BitLinear submodules with TritonBitLinearTrain or TritonBitLinearInfer."""
    n_rep = 0
    orig_bf16_bytes = 0
    packed_bytes = 0
    for name, child in list(module.named_children()):
        if isinstance(child, BitLinear):
            orig_bf16_bytes += child.weight.numel() * 2
            if mode == "train":
                setattr(module, name, TritonBitLinearTrain(child))
                packed_bytes += child.weight.numel() * 2
            else:
                inf = TritonBitLinearInfer(child)
                setattr(module, name, inf)
                packed_bytes += inf.packed_weight_bytes()
            n_rep += 1
        else:
            r, ob, pb = _replace_bitlinears(child, mode)
            n_rep += r
            orig_bf16_bytes += ob
            packed_bytes += pb
    return n_rep, orig_bf16_bytes, packed_bytes


def accelerate_v5_model(
    model: nn.Module,
    mode: str = "train",
    dot_precision: str = "tf32",
    use_triton_delta: bool = True,
    use_triton_bitlinear: bool = True,
    use_triton_rmsnorm: bool = True,
    fuse_projections: bool = True,
) -> Dict[str, float]:
    """In-place non-destructive upgrade of an EPBitNetModel to Triton G2 GPU kernels.

    Args:
        mode: "train" (keeps FP32/BF16 master weights with fused STE kernels)
              or "infer" (packs BitLinear weights to real 2-bit uint8 0.25B/weight + QKV/GateUp fusion).
        dot_precision: "tf32" (fast Tensor Core) or "ieee" (strict FP32) for Chunkwise Gated Delta.
    """
    assert mode in ("train", "infer")
    stats = {
        "n_delta_mixers": 0,
        "n_bitlinears": 0,
        "n_fused_groups": 0,
        "n_rmsnorms": 0,
        "bitlinear_bf16_mb": 0.0,
        "bitlinear_packed_mb": 0.0,
    }

    # 1. Horizontal QKV & Gate+Up 2-bit fusion for inference BEFORE individual BitLinear conversion
    if mode == "infer" and use_triton_bitlinear and fuse_projections:
        for blk in getattr(model, "blocks", []):
            mixer = getattr(blk, "mixer", None)
            if (
                isinstance(mixer, SurpriseGatedDeltaMixer)
                and isinstance(mixer.q_proj, BitLinear)
                and isinstance(mixer.k_proj, BitLinear)
                and isinstance(mixer.v_proj, BitLinear)
                and not hasattr(mixer.q_proj.norm, "weight")
            ):
                stats["bitlinear_bf16_mb"] += (
                    mixer.q_proj.weight.numel() + mixer.k_proj.weight.numel() + mixer.v_proj.weight.numel()
                ) * 2 / (1024**2)
                fused_qkv = TritonFusedMultiBitLinearInfer([mixer.q_proj, mixer.k_proj, mixer.v_proj])
                stats["bitlinear_packed_mb"] += fused_qkv.packed_weight_bytes() / (1024**2)
                mixer._fused_qkv = fused_qkv
                # Release original BF16/FP32 weight tensors to truly free GPU VRAM!
                mixer.q_proj = nn.Identity()
                mixer.k_proj = nn.Identity()
                mixer.v_proj = nn.Identity()
                mixer.step = _make_fused_qkv_step(mixer)
                stats["n_fused_groups"] += 1

            ffn = getattr(blk, "ffn", None)
            if (
                ffn is not None
                and isinstance(getattr(ffn, "gate_proj", None), BitLinear)
                and isinstance(getattr(ffn, "up_proj", None), BitLinear)
                and not hasattr(ffn.gate_proj.norm, "weight")
            ):
                stats["bitlinear_bf16_mb"] += (
                    ffn.gate_proj.weight.numel() + ffn.up_proj.weight.numel()
                ) * 2 / (1024**2)
                fused_gu = TritonFusedMultiBitLinearInfer([ffn.gate_proj, ffn.up_proj])
                stats["bitlinear_packed_mb"] += fused_gu.packed_weight_bytes() / (1024**2)
                ffn._fused_gate_up = fused_gu
                ffn.gate_proj = nn.Identity()
                ffn.up_proj = nn.Identity()
                ffn.forward = _make_fused_gate_up_forward(ffn)
                stats["n_fused_groups"] += 1

    # 2. Replace remaining BitLinear layers
    if use_triton_bitlinear:
        n_bl, ob, pb = _replace_bitlinears(model, mode=mode)
        stats["n_bitlinears"] = n_bl
        stats["bitlinear_bf16_mb"] += ob / (1024**2)
        stats["bitlinear_packed_mb"] += pb / (1024**2)

    # 3. Replace standalone RMSNorm layers
    if use_triton_rmsnorm:
        stats["n_rmsnorms"] = _replace_rmsnorms(model)

    # 4. Patch SurpriseGatedDeltaMixer.forward with Triton Chunkwise Gated Delta
    if use_triton_delta:
        for m in model.modules():
            if isinstance(m, SurpriseGatedDeltaMixer):
                has_fqkv = hasattr(m, "_fused_qkv") and m._fused_qkv is not None
                m.forward = _make_triton_delta_forward(m, dot_precision=dot_precision, fused_qkv=has_fqkv)
                stats["n_delta_mixers"] += 1

    return stats


# ===========================================================================
# 3. CUDA-Graph-Capturable GPU Triton OnlineEpisodicPrior & StaticPrior Step
# ===========================================================================

@triton.jit
def _episodic_ring_update_kernel(
    x_ptr,              # (B,) int64
    step_ptr,           # (1,) int64
    hist_ptr,           # (B, 6) int64
    prev_logp_ptr,      # (B, 256) float32
    prev_keys_ptr,      # (B, 5) int64
    ring_nb_ptr,        # (B, W) int64
    ring_ts_ptr,        # (B, W) int64
    ring_keys_ptr,      # (B, 5, W) int64
    cur_keys_ptr,       # (B, 5) int64
    surp_out_ptr,       # (B,) float32
    W: tl.constexpr,
):
    """Zero-branching O(1) episodic ring update & surprise scoring (1 CTA per batch item)."""
    b = tl.program_id(0)
    t = tl.load(step_ptr).to(tl.int64)
    x_val = tl.load(x_ptr + b).to(tl.int64)

    # 1. Score observed x_t under previous step's strictly-causal prediction
    cur_lp = tl.load(prev_logp_ptr + b * 256 + x_val).to(tl.float32)
    surp = tl.maximum(tl.minimum(-cur_lp / 0.6931471805599453, 20.0), 0.0)
    tl.store(surp_out_ptr + b, surp)

    # 2. Write (context_{t-1} -> x_t) into ring slot (t-1) % W when t >= 1
    if t >= 1:
        slot = (t - 1) % W
        tl.store(ring_nb_ptr + b * W + slot, x_val)
        tl.store(ring_ts_ptr + b * W + slot, t - 1)
        for oi in tl.static_range(0, 5):
            pk = tl.load(prev_keys_ptr + b * 5 + oi)
            tl.store(ring_keys_ptr + (b * 5 + oi) * W + slot, pk)

    # 3. Shift 6-byte rolling history & compute exact 48-bit collision-free context keys
    h1 = tl.load(hist_ptr + b * 6 + 1)
    h2 = tl.load(hist_ptr + b * 6 + 2)
    h3 = tl.load(hist_ptr + b * 6 + 3)
    h4 = tl.load(hist_ptr + b * 6 + 4)
    h5 = tl.load(hist_ptr + b * 6 + 5)
    tl.store(hist_ptr + b * 6 + 0, h1)
    tl.store(hist_ptr + b * 6 + 1, h2)
    tl.store(hist_ptr + b * 6 + 2, h3)
    tl.store(hist_ptr + b * 6 + 3, h4)
    tl.store(hist_ptr + b * 6 + 4, h5)
    tl.store(hist_ptr + b * 6 + 5, x_val)

    k1 = x_val
    k2 = (h5 << 8) | k1
    k3 = (h4 << 16) | k2
    k4 = (h3 << 24) | k3
    k6 = (h1 << 40) | (h2 << 32) | k4

    tl.store(cur_keys_ptr + b * 5 + 0, k1)
    tl.store(cur_keys_ptr + b * 5 + 1, k2)
    tl.store(cur_keys_ptr + b * 5 + 2, k3)
    tl.store(cur_keys_ptr + b * 5 + 3, k4)
    tl.store(cur_keys_ptr + b * 5 + 4, k6)
    tl.store(prev_keys_ptr + b * 5 + 0, k1)
    tl.store(prev_keys_ptr + b * 5 + 1, k2)
    tl.store(prev_keys_ptr + b * 5 + 2, k3)
    tl.store(prev_keys_ptr + b * 5 + 3, k4)
    tl.store(prev_keys_ptr + b * 5 + 4, k6)


@triton.jit
def _episodic_scatter_counts_kernel(
    step_ptr,           # (1,) int64
    ring_nb_ptr,        # (B, W) int64
    ring_ts_ptr,        # (B, W) int64
    ring_keys_ptr,      # (B, 5, W) int64
    cur_keys_ptr,       # (B, 5) int64
    c_buf_ptr,          # (B, 6, 256) float32 (zeroed before launch)
    n_buf_ptr,          # (B, 6) float32 (zeroed before launch)
    log_decay,          # float32 = log(decay)
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Parallel O(W) ring scan over W=2048 slots without allocating (B, W, 256) one-hot!"""
    b = tl.program_id(0)
    bw = tl.program_id(1)

    t = tl.load(step_ptr).to(tl.int64)
    offs = bw * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_w = offs < W

    ts = tl.load(ring_ts_ptr + b * W + offs, mask=mask_w, other=-1).to(tl.int64)
    nb = tl.load(ring_nb_ptr + b * W + offs, mask=mask_w, other=0).to(tl.int64)
    dt = t - ts
    valid_base = mask_w & (ts >= 0) & (dt >= 1) & (dt <= W)
    dt_f = tl.maximum(tl.minimum(dt, W), 1).to(tl.float32)
    w_base = tl.where(valid_base, tl.exp(log_decay * dt_f), 0.0)

    # Order 0
    tl.atomic_add(n_buf_ptr + b * 6 + 0, tl.sum(w_base, axis=0))
    tl.atomic_add(c_buf_ptr + (b * 6 + 0) * 256 + nb, w_base, mask=valid_base)

    # Orders 1, 2, 3, 4, 6 -> min_ts = 0, 1, 2, 3, 5
    # Unrolled statically for maximum speed and zero register spills
    k1_cur = tl.load(cur_keys_ptr + b * 5 + 0)
    k1_ring = tl.load(ring_keys_ptr + (b * 5 + 0) * W + offs, mask=mask_w, other=-1)
    v1 = valid_base & (t >= 0) & (ts >= 0) & (k1_ring == k1_cur)
    w1 = tl.where(v1, w_base, 0.0)
    tl.atomic_add(n_buf_ptr + b * 6 + 1, tl.sum(w1, axis=0))
    tl.atomic_add(c_buf_ptr + (b * 6 + 1) * 256 + nb, w1, mask=v1)

    k2_cur = tl.load(cur_keys_ptr + b * 5 + 1)
    k2_ring = tl.load(ring_keys_ptr + (b * 5 + 1) * W + offs, mask=mask_w, other=-1)
    v2 = valid_base & (t >= 1) & (ts >= 1) & (k2_ring == k2_cur)
    w2 = tl.where(v2, w_base, 0.0)
    tl.atomic_add(n_buf_ptr + b * 6 + 2, tl.sum(w2, axis=0))
    tl.atomic_add(c_buf_ptr + (b * 6 + 2) * 256 + nb, w2, mask=v2)

    k3_cur = tl.load(cur_keys_ptr + b * 5 + 2)
    k3_ring = tl.load(ring_keys_ptr + (b * 5 + 2) * W + offs, mask=mask_w, other=-1)
    v3 = valid_base & (t >= 2) & (ts >= 2) & (k3_ring == k3_cur)
    w3 = tl.where(v3, w_base, 0.0)
    tl.atomic_add(n_buf_ptr + b * 6 + 3, tl.sum(w3, axis=0))
    tl.atomic_add(c_buf_ptr + (b * 6 + 3) * 256 + nb, w3, mask=v3)

    k4_cur = tl.load(cur_keys_ptr + b * 5 + 3)
    k4_ring = tl.load(ring_keys_ptr + (b * 5 + 3) * W + offs, mask=mask_w, other=-1)
    v4 = valid_base & (t >= 3) & (ts >= 3) & (k4_ring == k4_cur)
    w4 = tl.where(v4, w_base, 0.0)
    tl.atomic_add(n_buf_ptr + b * 6 + 4, tl.sum(w4, axis=0))
    tl.atomic_add(c_buf_ptr + (b * 6 + 4) * 256 + nb, w4, mask=v4)

    k6_cur = tl.load(cur_keys_ptr + b * 5 + 4)
    k6_ring = tl.load(ring_keys_ptr + (b * 5 + 4) * W + offs, mask=mask_w, other=-1)
    v6 = valid_base & (t >= 5) & (ts >= 5) & (k6_ring == k6_cur)
    w6 = tl.where(v6, w_base, 0.0)
    tl.atomic_add(n_buf_ptr + b * 6 + 5, tl.sum(w6, axis=0))
    tl.atomic_add(c_buf_ptr + (b * 6 + 5) * 256 + nb, w6, mask=v6)


@triton.jit
def _episodic_backoff_finalize_kernel(
    c_buf_ptr,          # (B, 6, 256) float32 -> also cleared to 0.0 at end!
    n_buf_ptr,          # (B, 6) float32 -> also cleared to 0.0 at end!
    surp_ptr,           # (B,) float32
    prev_snorm_ptr,     # (B,) float32 (updated in-place)
    prev_logp_ptr,      # (B, 256) float32 (updated in-place)
    logp_out_ptr,       # (B, 256) float32
    efeat_out_ptr,      # (B, 3) float32
    FIX_ENTROPY: tl.constexpr,
):
    """Exact 6-level hierarchical Dirichlet backoff + log_softmax + 3D surprise features in 1 CTA/batch."""
    b = tl.program_id(0)
    v = tl.arange(0, 256)

    p = tl.full((256,), 1.0 / 256.0, dtype=tl.float32)

    # Order 0 (alpha=8.0)
    n0 = tl.load(n_buf_ptr + b * 6 + 0)
    c0 = tl.load(c_buf_ptr + (b * 6 + 0) * 256 + v)
    p = (c0 + 8.0 * p) / (n0 + 8.0)
    tl.store(c_buf_ptr + (b * 6 + 0) * 256 + v, 0.0)

    # Order 1 (alpha=1.5)
    n1 = tl.load(n_buf_ptr + b * 6 + 1)
    c1 = tl.load(c_buf_ptr + (b * 6 + 1) * 256 + v)
    p = (c1 + 1.5 * p) / (n1 + 1.5)
    tl.store(c_buf_ptr + (b * 6 + 1) * 256 + v, 0.0)

    # Order 2 (alpha=0.8)
    n2 = tl.load(n_buf_ptr + b * 6 + 2)
    c2 = tl.load(c_buf_ptr + (b * 6 + 2) * 256 + v)
    p = (c2 + 0.8 * p) / (n2 + 0.8)
    tl.store(c_buf_ptr + (b * 6 + 2) * 256 + v, 0.0)

    # Order 3 (alpha=0.4)
    n3 = tl.load(n_buf_ptr + b * 6 + 3)
    c3 = tl.load(c_buf_ptr + (b * 6 + 3) * 256 + v)
    p = (c3 + 0.4 * p) / (n3 + 0.4)
    tl.store(c_buf_ptr + (b * 6 + 3) * 256 + v, 0.0)

    # Order 4 (alpha=0.25)
    n4 = tl.load(n_buf_ptr + b * 6 + 4)
    c4 = tl.load(c_buf_ptr + (b * 6 + 4) * 256 + v)
    p = (c4 + 0.25 * p) / (n4 + 0.25)
    tl.store(c_buf_ptr + (b * 6 + 4) * 256 + v, 0.0)

    # Order 6 (alpha=0.15)
    n6 = tl.load(n_buf_ptr + b * 6 + 5)
    c6 = tl.load(c_buf_ptr + (b * 6 + 5) * 256 + v)
    p = (c6 + 0.15 * p) / (n6 + 0.15)
    tl.store(c_buf_ptr + (b * 6 + 5) * 256 + v, 0.0)

    # Clear n_buf[b, 0..5] for next step
    for oi in tl.static_range(0, 6):
        tl.store(n_buf_ptr + b * 6 + oi, 0.0)

    lp = tl.log(tl.maximum(p, 1e-12))
    m = tl.max(lp, axis=0)
    lse = m + tl.log(tl.sum(tl.exp(lp - m), axis=0))
    log_p_next = lp - lse

    tl.store(logp_out_ptr + b * 256 + v, log_p_next)
    tl.store(prev_logp_ptr + b * 256 + v, log_p_next)

    # Exact Shannon entropy for V5.1 (FIX_ENTROPY=True) or legacy V5 parity (entropy_next = 0.0 -> h_norm = -1.6)
    surp = tl.load(surp_ptr + b)
    s_norm = (surp - 4.0) / 2.5
    if FIX_ENTROPY:
        p_norm = tl.exp(log_p_next)
        ent = tl.sum(-p_norm * (log_p_next / 0.6931471805599453), axis=0)
        ent = tl.maximum(tl.minimum(ent, 8.0), 0.0)
        h_norm = (ent - 4.0) / 2.5
    else:
        h_norm = -1.6
    prev_sn = tl.load(prev_snorm_ptr + b)
    s_delta = s_norm - prev_sn
    tl.store(prev_snorm_ptr + b, s_norm)
    tl.store(efeat_out_ptr + b * 3 + 0, s_norm)
    tl.store(efeat_out_ptr + b * 3 + 1, h_norm)
    tl.store(efeat_out_ptr + b * 3 + 2, s_delta)


class _StaticPriorGraphState:
    """100% branchless, zero-CPU-sync GPU stepper for CompactByteNgramPrior (CUDA Graph safe)."""

    def __init__(self, prior, batch_size: int, device: torch.device):
        self.prior = prior
        self.B = batch_size
        self.device = device
        # Pre-normalize base rows 0..256 once (~257 KB in L2 cache!)
        with torch.no_grad():
            base_lp = -prior.base_logp_q.float() * _LOGP_SCALE
            self.base_logp_norm = torch.log_softmax(base_lp, dim=-1).contiguous()  # (257, 256)
            self.tail_logp_f = prior.tail_logp.float().contiguous()
            self.topk_ids_l = prior.topk_ids.long().contiguous()
            self.topk_vals_f = (-prior.topk_logp_q.float() * _LOGP_SCALE).contiguous()
            self.all_entropy_f = prior.all_entropy.float().contiguous()
            self.b_idx = torch.arange(batch_size, device=device, dtype=torch.long)

        self.hist = torch.zeros((batch_size, 4), dtype=torch.long, device=device)
        self.prev_row = torch.zeros((batch_size,), dtype=torch.int32, device=device)
        self.prev_s_norm = torch.zeros((batch_size,), dtype=torch.float32, device=device)

    def reset(self):
        self.hist.zero_()
        self.prev_row.zero_()
        self.prev_s_norm.zero_()

    def step(self, x_t: torch.Tensor, step_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branchless single-byte step returning (log_p_next, surprise_curr, e_feat_3d)."""
        p = self.prior
        prev_byte = self.hist[:, 3].clone()

        # 1. Score x_t under prev_row (100% branchless!)
        pr = self.prev_row.long()
        is_hi_p = pr >= 257
        hi_p = (pr - 257).clamp(min=0)
        b_row_p = torch.where(is_hi_p, prev_byte + 1, pr)
        base_val = self.base_logp_norm[b_row_p, x_t]
        tail_val = base_val + self.tail_logp_f[hi_p]
        ids_p = self.topk_ids_l[hi_p]  # (B, K)
        match = ids_p == x_t.unsqueeze(-1)
        any_match = match.any(dim=-1)
        slot = match.float().argmax(dim=-1)
        matched_val = self.topk_vals_f[hi_p, slot]
        hi_val = torch.where(any_match, matched_val, tail_val)
        logp_x_t = torch.where(is_hi_p, hi_val, base_val)
        surprise_curr = (-logp_x_t / LN2).clamp(min=0.0, max=20.0)

        # 2. Shift 4-byte history in-place
        new_hist = torch.cat([self.hist[:, 1:], x_t.unsqueeze(1)], dim=1)
        self.hist.copy_(new_hist)

        # 3. Longest-match row lookup (branchless using GPU scalar step_t)
        row = (x_t + 1).to(torch.int32)
        k2 = (self.hist[:, 2] << 8) | self.hist[:, 3]
        r2 = p.map2[k2].to(torch.int32)
        row = torch.where((step_t >= 1) & (r2 > 0), r2, row)

        if p.keys3.numel() > 0:
            k3 = ((self.hist[:, 1] << 16) | (self.hist[:, 2] << 8) | self.hist[:, 3]).to(torch.int32)
            pos3 = torch.searchsorted(p.keys3, k3)
            pos3_clip = pos3.clamp(max=p.keys3.numel() - 1)
            hit3 = (step_t >= 2) & (pos3 < p.keys3.numel()) & (p.keys3[pos3_clip] == k3)
            row = torch.where(hit3, (pos3_clip + p.row_off_3).to(torch.int32), row)

        if p.keys4.numel() > 0:
            k4_u64 = (self.hist[:, 0] << 24) | (self.hist[:, 1] << 16) | (self.hist[:, 2] << 8) | self.hist[:, 3]
            k4 = (k4_u64 - _INT32_SHIFT).to(torch.int32)
            pos4 = torch.searchsorted(p.keys4, k4)
            pos4_clip = pos4.clamp(max=p.keys4.numel() - 1)
            hit4 = (step_t >= 3) & (pos4 < p.keys4.numel()) & (p.keys4[pos4_clip] == k4)
            row = torch.where(hit4, (pos4_clip + p.row_off_4).to(torch.int32), row)

        # 4. Reconstruct full (B, 256) log_p_next (branchless!)
        rl = row.long()
        is_hi = rl >= 257
        hi_idx = (rl - 257).clamp(min=0)
        base_r = torch.where(is_hi, x_t + 1, rl)
        base_lp = self.base_logp_norm[base_r]  # (B, 256)
        hi_out = base_lp + self.tail_logp_f[hi_idx].unsqueeze(-1)
        hi_out.scatter_(1, self.topk_ids_l[hi_idx], self.topk_vals_f[hi_idx])
        log_p_next = torch.where(is_hi.unsqueeze(-1), hi_out, base_lp)

        entropy_next = self.all_entropy_f[rl]
        s_norm = (surprise_curr - p.mean_surprise) / p.std_surprise
        h_norm = (entropy_next - p.mean_entropy) / p.std_entropy
        s_delta = s_norm - self.prev_s_norm
        e_feat = torch.stack([s_norm, h_norm, s_delta], dim=-1)

        self.prev_row.copy_(row)
        self.prev_s_norm.copy_(s_norm)
        return log_p_next, surprise_curr, e_feat


class _EpisodicPriorGraphState:
    """Triton-fused zero-sync GPU stepper for OnlineEpisodicPrior (CUDA Graph safe)."""

    def __init__(self, epi: OnlineEpisodicPrior, batch_size: int, device: torch.device):
        self.W = epi.window
        self.log_decay = float(math.log(epi.decay))
        self.fix_entropy = bool(getattr(epi, "fix_entropy", False))
        self.B = batch_size
        self.device = device

        self.hist = torch.zeros((batch_size, 6), dtype=torch.int64, device=device)
        self.prev_logp = torch.full((batch_size, 256), -math.log(256.0), dtype=torch.float32, device=device)
        self.prev_keys = torch.zeros((batch_size, 5), dtype=torch.int64, device=device)
        self.cur_keys = torch.zeros((batch_size, 5), dtype=torch.int64, device=device)
        self.prev_snorm = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        self.ring_nb = torch.zeros((batch_size, self.W), dtype=torch.int64, device=device)
        self.ring_ts = torch.full((batch_size, self.W), -1, dtype=torch.int64, device=device)
        self.ring_keys = torch.zeros((batch_size, 5, self.W), dtype=torch.int64, device=device)

        # Persistent zero-initialized scratch buffers (auto-cleared at end of finalize kernel!)
        self.c_buf = torch.zeros((batch_size, 6, 256), dtype=torch.float32, device=device)
        self.n_buf = torch.zeros((batch_size, 6), dtype=torch.float32, device=device)
        self.surp_out = torch.empty((batch_size,), dtype=torch.float32, device=device)
        self.logp_out = torch.empty((batch_size, 256), dtype=torch.float32, device=device)
        self.efeat_out = torch.empty((batch_size, 3), dtype=torch.float32, device=device)

    def reset(self):
        self.hist.zero_()
        self.prev_logp.fill_(-math.log(256.0))
        self.prev_keys.zero_()
        self.cur_keys.zero_()
        self.prev_snorm.zero_()
        self.ring_nb.zero_()
        self.ring_ts.fill_(-1)
        self.ring_keys.zero_()
        self.c_buf.zero_()
        self.n_buf.zero_()

    def step(self, x_t: torch.Tensor, step_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, W = self.B, self.W
        _episodic_ring_update_kernel[(B,)](
            x_t, step_t, self.hist, self.prev_logp, self.prev_keys,
            self.ring_nb, self.ring_ts, self.ring_keys, self.cur_keys, self.surp_out,
            W=W, num_warps=1,
        )
        BLOCK_W = 256
        _episodic_scatter_counts_kernel[(B, triton.cdiv(W, BLOCK_W))](
            step_t, self.ring_nb, self.ring_ts, self.ring_keys, self.cur_keys,
            self.c_buf, self.n_buf, self.log_decay,
            W=W, BLOCK_W=BLOCK_W, num_warps=4,
        )
        _episodic_backoff_finalize_kernel[(B,)](
            self.c_buf, self.n_buf, self.surp_out, self.prev_snorm,
            self.prev_logp, self.logp_out, self.efeat_out,
            FIX_ENTROPY=self.fix_entropy,
            num_warps=4,
        )
        return self.logp_out, self.surp_out, self.efeat_out


# ===========================================================================
# 4. Full-Model V5 CUDA Graph Runner (Zero Python Overhead Streaming Decode!)
# ===========================================================================

class V5CUDAGraphRunner:
    """Captures the ENTIRE V5-Hippocampus single-byte step into one static CUDA Graph.

    Eliminates the Python-CUDA kernel launch wall (`55 B/s` -> `2,000+ B/s` at B=1,
    `100,000+ B/s` batched at B=64/128) while maintaining exact streaming parity!
    """

    def __init__(
        self,
        model: nn.Module,
        prior=None,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ):
        assert not model.cfg.use_entropy_mod and not model.is_hierarchical, (
            "V5CUDAGraphRunner supports flat V5 Hippocampus / Delta / GLA models."
        )
        self.model = model.eval()
        self.prior = prior
        self.B = int(batch_size)
        self.dtype = dtype
        self.device = next(model.parameters()).device

        # Static persistent GPU state buffers
        self.x_in = torch.zeros((self.B,), dtype=torch.long, device=self.device)
        self.step_t = torch.zeros((), dtype=torch.int64, device=self.device)
        self.ood_ema_d = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.prev_neural_lp = torch.full((self.B, model.cfg.vocab_size), -math.log(float(model.cfg.vocab_size)), dtype=torch.float32, device=self.device)
        self.logits_out = torch.empty((self.B, model.cfg.vocab_size), dtype=dtype, device=self.device)

        self.static_prior_state = (
            _StaticPriorGraphState(prior, self.B, self.device)
            if (model.has_static_signal and prior is not None)
            else None
        )
        self.episodic_state = (
            _EpisodicPriorGraphState(model.episodic_prior, self.B, self.device)
            if model.episodic_prior is not None
            else None
        )
        self.block_states = [blk.init_state(self.B, self.device, dtype) for blk in model.blocks]

        self._graph = self._capture()
        self.reset()

    @torch.no_grad()
    def _forward_one_step_inplace(self) -> None:
        m = self.model
        cfg = m.cfg
        x_t = self.x_in

        log_p_next = None
        log_p_epi = None
        surp_stat = None
        surp_epi = None
        e_stat = None
        e_epi = None
        e_feat = None

        if self.static_prior_state is not None:
            log_p_next, surp_stat, e_stat = self.static_prior_state.step(x_t, self.step_t)
        if self.episodic_state is not None:
            log_p_epi, surp_epi, e_epi = self.episodic_state.step(x_t, self.step_t)

        if e_stat is not None and e_epi is not None:
            novelty_gap = e_stat[:, 0] - e_epi[:, 0]
            e_feat = torch.cat([e_stat, e_epi[:, :2], novelty_gap.unsqueeze(-1)], dim=-1)
        elif e_stat is not None:
            e_feat = e_stat
        elif e_epi is not None:
            e_feat = e_epi

        h = m.byte_emb(x_t).to(self.dtype)
        if m.ent_in_proj is not None and e_feat is not None:
            h = h + m.ent_in_proj(e_feat.to(self.dtype))

        film_e = e_feat if cfg.use_entropy_film else None

        # Step all blocks updating static state tensors in-place!
        for i, blk in enumerate(m.blocks):
            st = self.block_states[i]
            h_in = blk.norm1(h)
            if blk.film1 is not None and film_e is not None:
                h_in = blk.film1(h_in, film_e)
            # Call mixer.step on temporary view and copy state back IN-PLACE into static buffers
            tmp_st = {"conv_buf": st["conv_buf"], "S": st["S"]}
            mix_out, new_st = blk.mixer.step(h_in, tmp_st, e_feat_t=film_e)
            if new_st["conv_buf"].data_ptr() != st["conv_buf"].data_ptr():
                st["conv_buf"].copy_(new_st["conv_buf"])
            if new_st["S"].data_ptr() != st["S"].data_ptr():
                st["S"].copy_(new_st["S"])
            h = h + mix_out

            h2 = blk.norm2(h)
            if blk.film2 is not None and film_e is not None:
                h2 = blk.film2(h2, film_e)
            h = h + blk.ffn(h2)

        h = m.final_norm(h)
        neural_logits = m.lm_head(h)

        ood_src = getattr(cfg, "ood_gate_source", "auto")
        surp_ref = None
        if cfg.use_ood_adaptive_gate and surp_epi is not None and m.episodic_gate is not None:
            if ood_src == "static" or (ood_src == "auto" and surp_stat is not None):
                surp_ref = surp_stat
            elif ood_src == "neural" or (ood_src == "auto" and surp_stat is None):
                cur_nlp = self.prev_neural_lp.gather(1, x_t.long().unsqueeze(-1)).squeeze(-1)
                surp_ref = (-cur_nlp / LN2).clamp(min=0.0, max=20.0)
                self.prev_neural_lp.copy_(F.log_softmax(neural_logits.float(), dim=-1))

        if surp_ref is not None:
            rho = cfg.ood_ema_rho
            new_ema = rho * self.ood_ema_d + (1.0 - rho) * (surp_ref - surp_epi)
            self.ood_ema_d.copy_(new_ema)
            tau = torch.sigmoid(cfg.ood_gate_slope * (self.ood_ema_d - cfg.ood_gate_threshold)).unsqueeze(-1).to(self.dtype)
            base_neural_lp = F.log_softmax(neural_logits.float(), dim=-1).to(self.dtype)
            logits = (1.0 - cfg.ood_neural_damp * tau) * base_neural_lp
            if m.prior_gate is not None and log_p_next is not None and e_feat is not None:
                gate_in = torch.cat([h, e_feat.to(self.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(m.prior_gate(gate_in)) * (1.0 - tau)
                logits = logits + lam * log_p_next.to(self.dtype)
            if m.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
                gate_in_epi = torch.cat([h, e_feat.to(self.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(m.episodic_gate(gate_in_epi))
                lam_epi_ood = lam_epi + tau * (1.0 - lam_epi).clamp(min=0.0)
                logits = logits + lam_epi_ood * log_p_epi.to(self.dtype)
        else:
            logits = neural_logits
            if m.prior_gate is not None and log_p_next is not None and e_feat is not None:
                gate_in = torch.cat([h, e_feat.to(self.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(m.prior_gate(gate_in))
                logits = logits + lam * log_p_next.to(self.dtype)
            if m.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
                gate_in_epi = torch.cat([h, e_feat.to(self.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(m.episodic_gate(gate_in_epi))
                logits = logits + lam_epi * log_p_epi.to(self.dtype)

        self.logits_out.copy_(logits)
        self.step_t.add_(1)

    @torch.no_grad()
    def _capture(self) -> torch.cuda.CUDAGraph:
        # Warmup on a side stream (compiles Triton kernels & settles autotuner BEFORE capture!)
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(4):
                self._forward_one_step_inplace()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.reset()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_one_step_inplace()
        torch.cuda.synchronize(self.device)
        return g

    @torch.no_grad()
    def reset(self) -> None:
        self.step_t.zero_()
        self.ood_ema_d.zero_()
        self.prev_neural_lp.fill_(-math.log(float(self.model.cfg.vocab_size)))
        if self.static_prior_state is not None:
            self.static_prior_state.reset()
        if self.episodic_state is not None:
            self.episodic_state.reset()
        for st in self.block_states:
            st["conv_buf"].zero_()
            st["S"].zero_()

    @torch.no_grad()
    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        """Execute 1 full autoregressive byte step via a single cudaGraphLaunch."""
        self.x_in.copy_(x_t)
        self._graph.replay()
        return self.logits_out
