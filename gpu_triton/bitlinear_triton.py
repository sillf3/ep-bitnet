"""Triton GPU kernels for 1.58-bit BitLinear (Real 2-bit W2A8 Inference + Fused STE Training).

Layout Innovation (4-Slab Contiguous 2-bit Packing):
  Every 128 consecutive input channels (K) are partitioned into 4 contiguous 32-element slabs:
      slab0 = [0..31], slab1 = [32..63], slab2 = [64..95], slab3 = [96..127]
  and packed into a single (32, N) uint8 tile (bits [1:0], [3:2], [5:4], [7:6]), storing
  u = w + 1 in {0, 1, 2} (zero-padded K_pad % 128 == 0 uses u = 1 -> w = 0).

  Why this layout is optimal on Blackwell (sm_120) / Ampere / Hopper:
    1. 0.25 bytes/weight (8x smaller than BF16, 16x smaller than FP32) with ONE unified tensor.
    2. 100% coalesced uint8 loads along N for W_packed AND 100% coalesced 32-byte int8 loads for A.
    3. Zero register permutes / reshapes: 2 bitwise ops unpack directly into 4 (32, BLOCK_N) int8 tiles.
    4. Feeds directly into native INT8 Tensor Cores via tl.dot(a_int8, w_int8, out_dtype=tl.int32)
       with ZERO integer accumulation rounding error!
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ===========================================================================
# 1. Real 2-Bit 4-Slab Ternary Weight Packing & Unpacking
# ===========================================================================

def pack_ternary_weights_2bit(
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize FP/BF16 weight (N, K) to BitNet b1.58 ternary {-1, 0, +1} and pack 4 weights/byte.

    Returns:
        w_packed: (K_pad // 4, N) uint8 tensor in contiguous 4-slab layout (K_pad = ceil(K/128)*128)
        w_scale:  scalar FP32 tensor gamma = mean(|W|).clamp(min=eps)
        k_orig:   original K dimension
    """
    assert weight.ndim == 2, f"Expected 2D weight (N, K), got {weight.shape}"
    N, K = weight.shape
    with torch.no_grad():
        w_f = weight.float()
        gamma = w_f.abs().mean().clamp(min=eps)
        w_q = torch.clamp(torch.round(w_f / gamma), -1.0, 1.0).to(torch.int8)  # (N, K) in {-1, 0, +1}

        K_pad = ((K + 127) // 128) * 128
        if K_pad > K:
            w_q = F.pad(w_q, (0, K_pad - K), value=0)

        # Transpose to (K_pad, N), reshape into (n_groups, 4, 32, N)
        u = (w_q.transpose(0, 1).contiguous() + 1).to(torch.uint8)  # (K_pad, N) in {0, 1, 2}
        n_groups = K_pad // 128
        u4 = u.view(n_groups, 4, 32, N)
        packed = (
            u4[:, 0, :, :]
            | (u4[:, 1, :, :] << 2)
            | (u4[:, 2, :, :] << 4)
            | (u4[:, 3, :, :] << 6)
        )  # (n_groups, 32, N) uint8
        w_packed = packed.reshape(n_groups * 32, N).contiguous()
    return w_packed, gamma.to(torch.float32), K


def unpack_ternary_weights_2bit(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    k_orig: int,
) -> torch.Tensor:
    """Reference unpacker returning dequantized FP32 weight (N, K_orig) for parity checks."""
    kp, N = w_packed.shape
    n_groups = kp // 32
    p = w_packed.view(n_groups, 32, N)
    s0 = (p & 3).to(torch.int8) - 1
    s1 = ((p >> 2) & 3).to(torch.int8) - 1
    s2 = ((p >> 4) & 3).to(torch.int8) - 1
    s3 = ((p >> 6) & 3).to(torch.int8) - 1
    w_kn = torch.stack([s0, s1, s2, s3], dim=1).reshape(n_groups * 128, N)
    w_nk = w_kn[:k_orig, :].transpose(0, 1).contiguous()
    return w_nk.float() * w_scale.float()


# ===========================================================================
# 2. Fused Triton RMSNorm + INT8 Activation Quantization (Inference & STE Training)
# ===========================================================================

@triton.jit
def _rms_norm_quant_int8_kernel(
    x_ptr,
    w_ptr,
    q_ptr,
    inv_scale_ptr,
    stride_x,
    stride_q,
    K,
    eps,
    HAS_NORM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_NORM:
        var = tl.sum(x * x, axis=0) / K
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x = x * rstd * w

    amax = tl.max(tl.abs(x), axis=0)
    amax = tl.maximum(amax, eps)
    scale = 127.0 / amax
    q_f = tl.extra.cuda.libdevice.rint(x * scale)
    q_f = tl.maximum(tl.minimum(q_f, 127.0), -128.0)
    q_i8 = q_f.to(tl.int8)

    tl.store(q_ptr + row * stride_q + cols, q_i8, mask=mask)
    tl.store(inv_scale_ptr + row, amax / 127.0)


def fused_act_quant_int8(x: torch.Tensor, eps: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused per-token absmax INT8 quantization returning (x_i8, inv_scale_fp32)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K).contiguous()
    M = x_2d.shape[0]
    BLOCK_K = triton.next_power_of_2(K)

    x_i8 = torch.empty((M, K), device=x.device, dtype=torch.int8)
    inv_scale = torch.empty((M,), device=x.device, dtype=torch.float32)
    num_warps = 4 if BLOCK_K <= 1024 else 8
    _rms_norm_quant_int8_kernel[(M,)](
        x_2d, x_2d, x_i8, inv_scale,
        x_2d.stride(0), x_i8.stride(0),
        K, eps, HAS_NORM=False, BLOCK_K=BLOCK_K, num_warps=num_warps,
    )
    return x_i8, inv_scale


def fused_rms_norm_act_quant_int8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton RMSNorm + per-token absmax INT8 quantization."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K).contiguous()
    M = x_2d.shape[0]
    BLOCK_K = triton.next_power_of_2(K)

    x_i8 = torch.empty((M, K), device=x.device, dtype=torch.int8)
    inv_scale = torch.empty((M,), device=x.device, dtype=torch.float32)
    num_warps = 4 if BLOCK_K <= 1024 else 8
    _rms_norm_quant_int8_kernel[(M,)](
        x_2d, norm_weight, x_i8, inv_scale,
        x_2d.stride(0), x_i8.stride(0),
        K, eps, HAS_NORM=True, BLOCK_K=BLOCK_K, num_warps=num_warps,
    )
    return x_i8, inv_scale


# --- Training STE Fused Kernels (Dequantized Output + Exact RMSNorm Backward) ---

@triton.jit
def _rms_norm_act_quant_ste_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x,
    stride_y,
    K,
    eps,
    HAS_NORM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_NORM:
        var = tl.sum(x * x, axis=0) / K
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x = x * rstd * w

    amax = tl.max(tl.abs(x), axis=0)
    amax = tl.maximum(amax, eps)
    scale = 127.0 / amax
    q_f = tl.extra.cuda.libdevice.rint(x * scale)
    q_f = tl.maximum(tl.minimum(q_f, 127.0), -128.0)
    y = q_f / scale

    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    stride_dy,
    stride_x,
    stride_dx,
    M,
    K,
    GROUP_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

    row_start = pid * GROUP_SIZE
    row_end = tl.minimum(row_start + GROUP_SIZE, M)
    for row in range(row_start, row_end):
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)

        x_hat = x * rstd
        wdy = w * dy
        dw_acc += dy * x_hat
        c1 = tl.sum(x_hat * wdy, axis=0) / K
        dx = (wdy - x_hat * c1) * rstd
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    tl.store(dw_partial_ptr + pid * K + cols, dw_acc, mask=mask)


class _FusedActQuantSTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        M = x_2d.shape[0]
        BLOCK_K = triton.next_power_of_2(K)
        y = torch.empty_like(x_2d)
        dummy = torch.empty((1,), device=x.device, dtype=torch.float32)
        num_warps = 4 if BLOCK_K <= 1024 else 8
        _rms_norm_act_quant_ste_fwd_kernel[(M,)](
            x_2d, dummy, y, dummy,
            x_2d.stride(0), y.stride(0),
            K, eps, HAS_NORM=False, BLOCK_K=BLOCK_K, num_warps=num_warps,
        )
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _FusedRMSNormActQuantSTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        M = x_2d.shape[0]
        BLOCK_K = triton.next_power_of_2(K)
        y = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        num_warps = 4 if BLOCK_K <= 1024 else 8
        _rms_norm_act_quant_ste_fwd_kernel[(M,)](
            x_2d, weight, y, rstd,
            x_2d.stride(0), y.stride(0),
            K, eps, HAS_NORM=True, BLOCK_K=BLOCK_K, num_warps=num_warps,
        )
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

        # Pick GROUP_SIZE so ~128-256 CTAs run in parallel and dw partial reduction is tiny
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


@triton.jit
def _weight_ternary_quant_kernel(
    w_ptr,
    wq_ptr,
    gamma_ptr,
    n_elements,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.maximum(tl.load(gamma_ptr).to(tl.float32), eps)
    q = tl.extra.cuda.libdevice.rint(w / gamma)
    q = tl.maximum(tl.minimum(q, 1.0), -1.0) * gamma
    tl.store(wq_ptr + offs, q.to(wq_ptr.dtype.element_ty), mask=mask)


class _FusedWeightTernarySTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        w_c = w.contiguous()
        n = w_c.numel()
        gamma = w_c.abs().mean()
        wq = torch.empty(w_c.shape, device=w_c.device, dtype=out_dtype)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _weight_ternary_quant_kernel[grid](w_c, wq, gamma, n, eps, BLOCK_SIZE=BLOCK, num_warps=4)
        return wq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None


def fused_act_quant_ste(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _FusedActQuantSTEFn.apply(x, eps)


def fused_rms_norm_act_quant_ste(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _FusedRMSNormActQuantSTEFn.apply(x, weight, eps)


def fused_weight_ternary_ste(w: torch.Tensor, eps: float = 1e-5, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return _FusedWeightTernarySTEFn.apply(w, eps, out_dtype)


# ===========================================================================
# 3. Real 2-Bit W2A8 Triton Kernels (Low-Batch GEMV + INT8 Tensor Core GEMM)
# ===========================================================================

@triton.jit
def _w2a8_gemv_kernel(
    a_ptr,          # (M, K) int8
    w_packed_ptr,   # (K_pad // 4, N) uint8 — 4-slab layout
    inv_scale_ptr,  # (M,) float32
    w_scale_ptr,    # scalar float32
    bias_ptr,       # (N,) float32/bf16 or dummy
    c_ptr,          # (M, N) bf16/fp16/fp32
    M, N, K,
    stride_am, stride_ak,
    stride_wk, stride_wn,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Memory-bandwidth-optimal 2-bit unpack GEMV for low batch sizes (M <= 16).

    Reads only 0.25 bytes/weight (8x less HBM traffic than BF16) with 100% coalesced
    access along N and exact integer accumulation!
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    n_groups = tl.cdiv(K, 128)
    offs_32 = tl.arange(0, 32)

    for g in range(n_groups):
        k_base = g * 128
        kp_offs = g * 32 + offs_32
        # Single coalesced uint8 load fetches 128 * BLOCK_N weights in 32 * BLOCK_N bytes!
        p = tl.load(
            w_packed_ptr + kp_offs[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=mask_n[None, :],
            other=0x55,  # 0b01010101 -> all zeros (u=1 -> w=0)
        )
        w0 = ((p & 3).to(tl.int8) - 1).to(tl.int32)
        w1 = (((p >> 2) & 3).to(tl.int8) - 1).to(tl.int32)
        w2 = (((p >> 4) & 3).to(tl.int8) - 1).to(tl.int32)
        w3 = (((p >> 6) & 3).to(tl.int8) - 1).to(tl.int32)

        k0 = k_base + offs_32
        k1 = k_base + 32 + offs_32
        k2 = k_base + 64 + offs_32
        k3 = k_base + 96 + offs_32

        a0 = tl.load(a_ptr + offs_m[:, None] * stride_am + k0[None, :] * stride_ak, mask=mask_m[:, None] & (k0[None, :] < K), other=0).to(tl.int32)
        a1 = tl.load(a_ptr + offs_m[:, None] * stride_am + k1[None, :] * stride_ak, mask=mask_m[:, None] & (k1[None, :] < K), other=0).to(tl.int32)
        a2 = tl.load(a_ptr + offs_m[:, None] * stride_am + k2[None, :] * stride_ak, mask=mask_m[:, None] & (k2[None, :] < K), other=0).to(tl.int32)
        a3 = tl.load(a_ptr + offs_m[:, None] * stride_am + k3[None, :] * stride_ak, mask=mask_m[:, None] & (k3[None, :] < K), other=0).to(tl.int32)

        # Accumulate exact int32 dot products across all 4 slabs
        # For M=1..8, broadcasting (BLOCK_M, 32, 1) * (1, 32, BLOCK_N) reduces along 32 cleanly
        acc += tl.sum(a0[:, :, None] * w0[None, :, :], axis=1)
        acc += tl.sum(a1[:, :, None] * w1[None, :, :], axis=1)
        acc += tl.sum(a2[:, :, None] * w2[None, :, :], axis=1)
        acc += tl.sum(a3[:, :, None] * w3[None, :, :], axis=1)

    w_scale = tl.load(w_scale_ptr).to(tl.float32)
    inv_s = tl.load(inv_scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    out = acc.to(tl.float32) * (inv_s[:, None] * w_scale)

    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = out + b[None, :]

    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        out.to(c_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _w2a8_gemv_m1_splitk_kernel(
    a_ptr,          # (K,) int8
    w_packed_ptr,   # (K_pad // 4, N) uint8 — 4-slab layout
    partial_ptr,    # (SPLIT_K, N) int32
    N, K,
    stride_wk, stride_wn,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Ultra-fast Split-K 2-bit unpack GEMV specifically for M=1 streaming decode.

    Saturates all SMs on RTX 5070 even for compact N=384..2048 layers by splitting
    the K-groups across SPLIT_K CTAs, reading 0.25 bytes/weight with zero-overhead int32 math.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_32 = tl.arange(0, 32)

    n_groups = tl.cdiv(K, 128)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for g in range(pid_k, n_groups, SPLIT_K):
        k_base = g * 128
        kp_offs = g * 32 + offs_32
        p = tl.load(
            w_packed_ptr + kp_offs[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=mask_n[None, :],
            other=0x55,
        )
        w0 = ((p & 3).to(tl.int8) - 1).to(tl.int32)
        w1 = (((p >> 2) & 3).to(tl.int8) - 1).to(tl.int32)
        w2 = (((p >> 4) & 3).to(tl.int8) - 1).to(tl.int32)
        w3 = (((p >> 6) & 3).to(tl.int8) - 1).to(tl.int32)

        k0 = k_base + offs_32
        k1 = k_base + 32 + offs_32
        k2 = k_base + 64 + offs_32
        k3 = k_base + 96 + offs_32

        a0 = tl.load(a_ptr + k0, mask=k0 < K, other=0).to(tl.int32)
        a1 = tl.load(a_ptr + k1, mask=k1 < K, other=0).to(tl.int32)
        a2 = tl.load(a_ptr + k2, mask=k2 < K, other=0).to(tl.int32)
        a3 = tl.load(a_ptr + k3, mask=k3 < K, other=0).to(tl.int32)

        acc += tl.sum(a0[:, None] * w0 + a1[:, None] * w1 + a2[:, None] * w2 + a3[:, None] * w3, axis=0)

    tl.store(partial_ptr + pid_k * N + offs_n, acc, mask=mask_n)


@triton.jit
def _w2a8_gemv_m1_nosplit_kernel(
    a_ptr,          # (K,) int8
    w_packed_ptr,   # (K_pad // 4, N) uint8 — 4-slab layout
    inv_scale_ptr,  # (1,) float32
    w_scale_ptr,    # (N,) float32 per-output-channel scale (supports exact fused QKV / GateUp!)
    bias_ptr,       # (N,)
    c_ptr,          # (N,)
    N, K,
    stride_wk, stride_wn,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-launch M=1 2-bit unpack GEMV (1 kernel, 0.25 bytes/weight, CUDA-Graph friendly)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_32 = tl.arange(0, 32)

    n_groups = tl.cdiv(K, 128)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for g in range(n_groups):
        k_base = g * 128
        kp_offs = g * 32 + offs_32
        p = tl.load(
            w_packed_ptr + kp_offs[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=mask_n[None, :],
            other=0x55,
        )
        w0 = ((p & 3).to(tl.int8) - 1).to(tl.int32)
        w1 = (((p >> 2) & 3).to(tl.int8) - 1).to(tl.int32)
        w2 = (((p >> 4) & 3).to(tl.int8) - 1).to(tl.int32)
        w3 = (((p >> 6) & 3).to(tl.int8) - 1).to(tl.int32)

        k0 = k_base + offs_32
        k1 = k_base + 32 + offs_32
        k2 = k_base + 64 + offs_32
        k3 = k_base + 96 + offs_32

        a0 = tl.load(a_ptr + k0, mask=k0 < K, other=0).to(tl.int32)
        a1 = tl.load(a_ptr + k1, mask=k1 < K, other=0).to(tl.int32)
        a2 = tl.load(a_ptr + k2, mask=k2 < K, other=0).to(tl.int32)
        a3 = tl.load(a_ptr + k3, mask=k3 < K, other=0).to(tl.int32)

        acc += tl.sum(a0[:, None] * w0 + a1[:, None] * w1 + a2[:, None] * w2 + a3[:, None] * w3, axis=0)

    inv_s = tl.load(inv_scale_ptr).to(tl.float32)
    w_s = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out = acc.to(tl.float32) * (inv_s * w_s)
    if HAS_BIAS:
        out += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(c_ptr + offs_n, out.to(c_ptr.dtype.element_ty), mask=mask_n)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _w2a8_gemm_int8tc_kernel(
    a_ptr,          # (M, K) int8
    w_packed_ptr,   # (K_pad // 4, N) uint8 — 4-slab layout
    inv_scale_ptr,  # (M,) float32
    w_scale_ptr,    # (N,) float32 per-output-channel scale
    bias_ptr,       # (N,)
    c_ptr,          # (M, N)
    M, N, K,
    stride_am, stride_ak,
    stride_wk, stride_wn,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """High-throughput Real 2-Bit W2A8 INT8 Tensor-Core GEMM (Blackwell sm_120 s8xs8->s32).

    Inner loop loads 1 packed (32, BLOCK_N) uint8 tile (8x HBM savings vs BF16),
    unpacks 4 contiguous (32, BLOCK_N) int8 tiles in registers with 2 bitwise ops,
    and executes 4 back-to-back native INT8 Tensor Core tl.dot() calls with 0 rounding error!
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_32 = tl.arange(0, 32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    n_groups = tl.cdiv(K, 128)

    for g in range(n_groups):
        k_base = g * 128
        kp_offs = g * 32 + offs_32
        p = tl.load(
            w_packed_ptr + kp_offs[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=mask_n[None, :],
            other=0x55,
        )
        w0 = (p & 3).to(tl.int8) - 1
        w1 = ((p >> 2) & 3).to(tl.int8) - 1
        w2 = ((p >> 4) & 3).to(tl.int8) - 1
        w3 = ((p >> 6) & 3).to(tl.int8) - 1

        k0 = k_base + offs_32
        k1 = k_base + 32 + offs_32
        k2 = k_base + 64 + offs_32
        k3 = k_base + 96 + offs_32

        a0 = tl.load(a_ptr + offs_m[:, None] * stride_am + k0[None, :] * stride_ak, mask=mask_m[:, None] & (k0[None, :] < K), other=0)
        a1 = tl.load(a_ptr + offs_m[:, None] * stride_am + k1[None, :] * stride_ak, mask=mask_m[:, None] & (k1[None, :] < K), other=0)
        a2 = tl.load(a_ptr + offs_m[:, None] * stride_am + k2[None, :] * stride_ak, mask=mask_m[:, None] & (k2[None, :] < K), other=0)
        a3 = tl.load(a_ptr + offs_m[:, None] * stride_am + k3[None, :] * stride_ak, mask=mask_m[:, None] & (k3[None, :] < K), other=0)

        acc = tl.dot(a0, w0, acc, out_dtype=tl.int32)
        acc = tl.dot(a1, w1, acc, out_dtype=tl.int32)
        acc = tl.dot(a2, w2, acc, out_dtype=tl.int32)
        acc = tl.dot(a3, w3, acc, out_dtype=tl.int32)

    w_s = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    inv_s = tl.load(inv_scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    out = acc.to(tl.float32) * (inv_s[:, None] * w_s[None, :])

    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = out + b[None, :]

    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        out.to(c_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def triton_w2a8_matmul(
    x_i8: torch.Tensor,
    inv_scale: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale_vec: torch.Tensor,
    k_orig: int,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dispatch real 2-bit W2A8 matmul on pre-quantized INT8 activations (M, K) x packed (K//4, N)."""
    M, K = x_i8.shape
    N = w_packed.shape[1]
    assert K == k_orig
    if w_scale_vec.ndim == 0:
        w_scale_vec = w_scale_vec.expand(N).contiguous()
    out = torch.empty((M, N), device=x_i8.device, dtype=out_dtype)
    has_bias = bias is not None
    b_ptr = bias if has_bias else w_scale_vec

    if M == 1:
        # Single-launch GEMV for ultra-low M=1 latency (works cleanly inside CUDA Graphs!)
        BLOCK_N = 128 if N >= 4096 else (64 if N >= 64 else triton.next_power_of_2(N))
        grid = (triton.cdiv(N, BLOCK_N),)
        _w2a8_gemv_m1_nosplit_kernel[grid](
            x_i8, w_packed, inv_scale, w_scale_vec, b_ptr, out,
            N, K, w_packed.stride(0), w_packed.stride(1),
            HAS_BIAS=has_bias, BLOCK_N=BLOCK_N, num_warps=4,
        )
    else:
        # M >= 2: Blackwell native INT8 Tensor Core GEMM (s8xs8->s32) handles M=2..4096+ blazing fast!
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
        _w2a8_gemm_int8tc_kernel[grid](
            x_i8, w_packed, inv_scale, w_scale_vec, b_ptr, out,
            M, N, K,
            x_i8.stride(0), x_i8.stride(1),
            w_packed.stride(0), w_packed.stride(1),
            out.stride(0), out.stride(1),
            HAS_BIAS=has_bias,
        )
    return out


def triton_w2a8_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    k_orig: int,
    norm_weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Full fused W2A8 BitLinear inference: [RMSNorm +] INT8 Quant -> Real 2-bit W2A8 GEMV/GEMM."""
    orig_shape = x.shape
    N = w_packed.shape[1]
    if norm_weight is not None:
        x_i8, inv_scale = fused_rms_norm_act_quant_int8(x, norm_weight, eps=eps)
    else:
        x_i8, inv_scale = fused_act_quant_int8(x, eps=eps)
    out = triton_w2a8_matmul(
        x_i8, inv_scale, w_packed, w_scale, k_orig, bias=bias, out_dtype=x.dtype,
    )
    return out.view(*orig_shape[:-1], N)


# ===========================================================================
# 4. Drop-in PyTorch Modules (Training Fused STE & Real 2-bit Inference)
# ===========================================================================

class TritonBitLinearTrain(nn.Module):
    """Drop-in replacement for BitLinear during GPU training using fused Triton STE kernels."""

    def __init__(self, orig_module: nn.Module):
        super().__init__()
        self.in_features = orig_module.in_features
        self.out_features = orig_module.out_features
        self.eps = orig_module.eps
        self.has_norm = hasattr(orig_module.norm, "weight")
        self.norm = orig_module.norm
        self.weight = orig_module.weight
        self.bias = orig_module.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_norm:
            x_q = fused_rms_norm_act_quant_ste(x, self.norm.weight, self.eps)
        else:
            x_q = fused_act_quant_ste(x, self.eps)
        if self.training:
            if getattr(self, "_cached_wq", None) is not None:
                self._cached_wq = None
                self._cached_wq_ver = -1
            w_q = fused_weight_ternary_ste(self.weight, self.eps, out_dtype=x_q.dtype)
        else:
            ver = self.weight._version
            cached = getattr(self, "_cached_wq", None)
            if cached is None or getattr(self, "_cached_wq_ver", -1) != ver or cached.device != self.weight.device or cached.dtype != x_q.dtype:
                with torch.no_grad():
                    cached = fused_weight_ternary_ste(self.weight, self.eps, out_dtype=x_q.dtype)
                    self._cached_wq = cached
                    self._cached_wq_ver = ver
            w_q = cached
        return F.linear(x_q, w_q, self.bias.to(x_q.dtype) if self.bias is not None else None)


class TritonBitLinearInfer(nn.Module):
    """True 2-bit Packed Inference Module (0.25 bytes/weight in GPU HBM!).

    Replaces BF16/FP32 weight storage with compact uint8 4-slab 2-bit buffer + FP32 scale,
    running fused RMSNorm+INT8 quant + Triton W2A8 GEMV / INT8 Tensor Core GEMM.
    """

    def __init__(self, orig_module: nn.Module):
        super().__init__()
        self.in_features = orig_module.in_features
        self.out_features = orig_module.out_features
        self.eps = orig_module.eps
        self.has_norm = hasattr(orig_module.norm, "weight")
        if self.has_norm:
            self.register_buffer("norm_weight", orig_module.norm.weight.detach().float().clone())
        else:
            self.norm_weight = None

        w_packed, w_scale, k_orig = pack_ternary_weights_2bit(orig_module.weight.detach(), eps=self.eps)
        self.register_buffer("w_packed", w_packed)
        self.register_buffer("w_scale", w_scale.expand(self.out_features).contiguous())
        self.k_orig = k_orig

        if orig_module.bias is not None:
            self.register_buffer("bias", orig_module.bias.detach().clone())
        else:
            self.bias = None

    def packed_weight_bytes(self) -> int:
        return int(self.w_packed.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_w2a8_linear(
            x,
            self.w_packed,
            self.w_scale,
            self.k_orig,
            norm_weight=self.norm_weight,
            bias=self.bias,
            eps=self.eps,
        )


class TritonFusedMultiBitLinearInfer(nn.Module):
    """Exact horizontal fusion of multiple BitLinear projections sharing the same input (e.g. QKV or Gate+Up).

    Preserves each sub-projection's exact BitNet b1.58 scalar gamma via per-column w_scale (N_total,),
    executing 1 activation quant + 1 W2A8 2-bit kernel instead of K separate quant + K matmuls!
    """

    def __init__(self, modules: list[nn.Module]):
        super().__init__()
        assert len(modules) >= 2
        self.in_features = modules[0].in_features
        self.out_splits = [m.out_features for m in modules]
        self.out_features = sum(self.out_splits)
        self.eps = modules[0].eps
        for m in modules:
            assert m.in_features == self.in_features
            assert not hasattr(m.norm, "weight"), "FusedMultiBitLinearInfer expects pre_norm=False (single_norm=True)"

        packed_list = []
        scale_list = []
        bias_list = []
        has_any_bias = any(m.bias is not None for m in modules)
        k_orig = self.in_features
        for m in modules:
            wp, ws, ko = pack_ternary_weights_2bit(m.weight.detach(), eps=self.eps)
            assert ko == k_orig
            packed_list.append(wp)
            scale_list.append(ws.expand(m.out_features).contiguous())
            if has_any_bias:
                b = m.bias.detach().clone() if m.bias is not None else torch.zeros(m.out_features, device=m.weight.device, dtype=m.weight.dtype)
                bias_list.append(b)

        self.register_buffer("w_packed", torch.cat(packed_list, dim=1).contiguous())
        self.register_buffer("w_scale", torch.cat(scale_list, dim=0).contiguous())
        self.k_orig = k_orig
        if has_any_bias:
            self.register_buffer("bias", torch.cat(bias_list, dim=0).contiguous())
        else:
            self.bias = None

    def packed_weight_bytes(self) -> int:
        return int(self.w_packed.numel())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        y = triton_w2a8_linear(
            x, self.w_packed, self.w_scale, self.k_orig,
            norm_weight=None, bias=self.bias, eps=self.eps,
        )
        return torch.split(y, self.out_splits, dim=-1)
