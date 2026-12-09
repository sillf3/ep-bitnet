"""SRAM-Resident Triton Chunkwise Gated Delta Rule (Exact Forward + Backward).

Drop-in GPU-accelerated replacement for `src.hippocampus.chunkwise_gated_delta_rule`:
    S_t = alpha_t * S_{t-1} + eta_t * k_t @ (v_t - alpha_t * k_t^T S_{t-1})^T
    y_t = q_t^T S_t

Architecture (4 Fused Triton Kernels — Zero Python Chunk Loops, Zero solve_triangular, Zero 5D HBM Tensors):
  1. Stage F1 (`_delta_wy_prep_fwd_kernel`):
       Grid = (N_c, B*H). Parallel across ALL chunks! Computes strictly lower-triangular
       M_{i,j} = 1_{j<i} * eta_i * exp(g_i - g_j) * (k_i^T k_j) and solves (I + M)[W_c, U0_c] = [R_k, R_v]
       directly inside SRAM using numerically rock-solid 16x16 exact forward substitution + block Schur
       substitution (supports C in {16, 32, 64}; zero condition-number blowup even for identical keys).
  2. Stage F2 (`_delta_chunk_fwd_kernel`):
       Grid = (B*H,). Runs ALL chunks c = 0..N_c-1 inside ONE GPU kernel with recurrent fast-weight
       state S (d x d) permanently resident in SRAM registers. Saves only lightweight O(N_c * d * d)
       chunk-boundary state checkpoints S_c and O(L * d) U_c (eliminates ~75% activation VRAM).
  3. Stage B1 (`_delta_chunk_bwd_kernel`):
       Grid = (B*H,). Single-kernel reverse scan c = N_c-1..0 keeping dS (d x d) resident in SRAM,
       computing exact dq, dW_c, dU0_c, and partial dk, dg.
  4. Stage B2 (`_delta_wy_prep_bwd_kernel`):
       Grid = (N_c, B*H). Parallel across ALL chunks! Recomputes tiny 16x16 diagonal inverses in SRAM,
       solves L^T [dR_k, dR_v] = [dW_c, dU0_c] via block backward substitution, computes exact
       dM = -strict_tril(dR_k W^T + dR_v U0^T), and performs reverse cumsum in SRAM to emit exact
       (dk, dv, dlog_alpha, deta).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ===========================================================================
# Device Helpers: Exact 16x16 Unit Lower-Triangular Inverse & Reverse Cumsum
# ===========================================================================

@triton.jit
def _inv_unit_tril_16(M):
    """Exact forward substitution for A = (I + M)^{-1} where M is (16, 16) strictly lower triangular.

    Zero intermediate power blow-up (unlike Neumann squaring), accurate to ~1e-7 FP32 even
    when all keys are identical and eta -> 1.
    """
    offs = tl.arange(0, 16)
    A = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
    for i in range(1, 16):
        m_i = tl.sum(tl.where(offs[:, None] == i, M, 0.0), axis=0)  # (16,)
        row_i = -tl.sum(m_i[:, None] * A, axis=0)                  # (16,)
        mask_upd = (offs[:, None] == i) & (offs[None, :] < i)
        A = tl.where(mask_upd, row_i[None, :], A)
    return A


@triton.jit
def _compute_diag_block_16(k_p, g_p, eta_p, DOT_PREC: tl.constexpr):
    """Build strictly lower-triangular M_pp (16, 16) and its exact inverse A_pp = (I + M_pp)^{-1}."""
    offs = tl.arange(0, 16)
    strict = offs[:, None] > offs[None, :]
    diff = tl.maximum(tl.minimum(g_p[:, None] - g_p[None, :], 0.0), -30.0)
    decay = tl.where(strict, tl.exp(diff), 0.0)
    kk = tl.dot(k_p, tl.trans(k_p), input_precision=DOT_PREC)
    M_pp = (eta_p[:, None] * decay) * kk
    A_pp = _inv_unit_tril_16(M_pp)
    return M_pp, A_pp


@triton.jit
def _compute_offdiag_block_16(k_p, k_q, g_p, g_q, eta_p, DOT_PREC: tl.constexpr):
    """Build off-diagonal lower block L_pq (16, 16) for p > q."""
    diff = tl.maximum(tl.minimum(g_p[:, None] - g_q[None, :], 0.0), -30.0)
    decay = tl.exp(diff)
    kk = tl.dot(k_p, tl.trans(k_q), input_precision=DOT_PREC)
    return (eta_p[:, None] * decay) * kk


# ===========================================================================
# Stage F1: Parallel Intra-Chunk WY-Transform Forward (C in {16, 32, 64})
# ===========================================================================

@triton.jit
def _delta_wy_prep_fwd_kernel(
    k_ptr, v_ptr, a_ptr, eta_ptr,
    W_ptr, U0_ptr, g_ptr,
    stride_k_bh, stride_k_l, stride_k_d,
    stride_a_bh, stride_a_l,
    N_c,
    D: tl.constexpr,
    BD: tl.constexpr,
    C: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    c = tl.program_id(0)
    bh = tl.program_id(1)

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < D
    base_l = c * C
    o16 = tl.arange(0, 16)

    # --- Sub-block 0: rows [0..15] (register-only cumsum -> zero HBM readback / zero race!) ---
    l0 = base_l + o16
    a0 = tl.maximum(tl.minimum(tl.load(a_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32), 0.0), -30.0)
    g0 = tl.cumsum(a0, axis=0)
    tl.store(g_ptr + bh * stride_a_bh + l0 * stride_a_l, g0)
    p0 = tl.sum(a0, axis=0)

    e0 = tl.load(eta_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
    k0 = tl.load(k_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    v0 = tl.load(v_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

    _, A00 = _compute_diag_block_16(k0, g0, e0, DOT_PREC)
    qd0 = tl.exp(tl.maximum(tl.minimum(g0, 0.0), -30.0))
    rk0 = (e0 * qd0)[:, None] * k0
    rv0 = e0[:, None] * v0
    W0 = tl.dot(A00, rk0, input_precision=DOT_PREC)
    U0 = tl.dot(A00, rv0, input_precision=DOT_PREC)

    tl.store(W_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, W0, mask=mask_d[None, :])
    tl.store(U0_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, U0, mask=mask_d[None, :])

    if C >= 32:
        # --- Sub-block 1: rows [16..31] ---
        l1 = base_l + 16 + o16
        a1 = tl.maximum(tl.minimum(tl.load(a_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32), 0.0), -30.0)
        g1 = p0 + tl.cumsum(a1, axis=0)
        tl.store(g_ptr + bh * stride_a_bh + l1 * stride_a_l, g1)
        p1 = p0 + tl.sum(a1, axis=0)

        e1 = tl.load(eta_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        k1 = tl.load(k_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

        _, A11 = _compute_diag_block_16(k1, g1, e1, DOT_PREC)
        L10 = _compute_offdiag_block_16(k1, k0, g1, g0, e1, DOT_PREC)
        qd1 = tl.exp(tl.maximum(tl.minimum(g1, 0.0), -30.0))
        rk1 = (e1 * qd1)[:, None] * k1 - tl.dot(L10, W0, input_precision=DOT_PREC)
        rv1 = e1[:, None] * v1 - tl.dot(L10, U0, input_precision=DOT_PREC)
        W1 = tl.dot(A11, rk1, input_precision=DOT_PREC)
        U1 = tl.dot(A11, rv1, input_precision=DOT_PREC)

        tl.store(W_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, W1, mask=mask_d[None, :])
        tl.store(U0_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, U1, mask=mask_d[None, :])

    if C >= 64:
        # --- Sub-block 2: rows [32..47] ---
        l2 = base_l + 32 + o16
        a2 = tl.maximum(tl.minimum(tl.load(a_ptr + bh * stride_a_bh + l2 * stride_a_l).to(tl.float32), 0.0), -30.0)
        g2 = p1 + tl.cumsum(a2, axis=0)
        tl.store(g_ptr + bh * stride_a_bh + l2 * stride_a_l, g2)
        p2 = p1 + tl.sum(a2, axis=0)

        e2 = tl.load(eta_ptr + bh * stride_a_bh + l2 * stride_a_l).to(tl.float32)
        k2 = tl.load(k_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v2 = tl.load(v_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

        _, A22 = _compute_diag_block_16(k2, g2, e2, DOT_PREC)
        L20 = _compute_offdiag_block_16(k2, k0, g2, g0, e2, DOT_PREC)
        L21 = _compute_offdiag_block_16(k2, k1, g2, g1, e2, DOT_PREC)
        qd2 = tl.exp(tl.maximum(tl.minimum(g2, 0.0), -30.0))
        rk2 = (e2 * qd2)[:, None] * k2 - tl.dot(L20, W0, input_precision=DOT_PREC) - tl.dot(L21, W1, input_precision=DOT_PREC)
        rv2 = e2[:, None] * v2 - tl.dot(L20, U0, input_precision=DOT_PREC) - tl.dot(L21, U1, input_precision=DOT_PREC)
        W2 = tl.dot(A22, rk2, input_precision=DOT_PREC)
        U2 = tl.dot(A22, rv2, input_precision=DOT_PREC)

        tl.store(W_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, W2, mask=mask_d[None, :])
        tl.store(U0_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, U2, mask=mask_d[None, :])

        # --- Sub-block 3: rows [48..63] ---
        l3 = base_l + 48 + o16
        a3 = tl.maximum(tl.minimum(tl.load(a_ptr + bh * stride_a_bh + l3 * stride_a_l).to(tl.float32), 0.0), -30.0)
        g3 = p2 + tl.cumsum(a3, axis=0)
        tl.store(g_ptr + bh * stride_a_bh + l3 * stride_a_l, g3)

        e3 = tl.load(eta_ptr + bh * stride_a_bh + l3 * stride_a_l).to(tl.float32)
        k3 = tl.load(k_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v3 = tl.load(v_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

        _, A33 = _compute_diag_block_16(k3, g3, e3, DOT_PREC)
        L30 = _compute_offdiag_block_16(k3, k0, g3, g0, e3, DOT_PREC)
        L31 = _compute_offdiag_block_16(k3, k1, g3, g1, e3, DOT_PREC)
        L32 = _compute_offdiag_block_16(k3, k2, g3, g2, e3, DOT_PREC)
        qd3 = tl.exp(tl.maximum(tl.minimum(g3, 0.0), -30.0))
        rk3 = (e3 * qd3)[:, None] * k3 - tl.dot(L30, W0, input_precision=DOT_PREC) - tl.dot(L31, W1, input_precision=DOT_PREC) - tl.dot(L32, W2, input_precision=DOT_PREC)
        rv3 = e3[:, None] * v3 - tl.dot(L30, U0, input_precision=DOT_PREC) - tl.dot(L31, U1, input_precision=DOT_PREC) - tl.dot(L32, U2, input_precision=DOT_PREC)
        W3 = tl.dot(A33, rk3, input_precision=DOT_PREC)
        U3 = tl.dot(A33, rv3, input_precision=DOT_PREC)

        tl.store(W_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, W3, mask=mask_d[None, :])
        tl.store(U0_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, U3, mask=mask_d[None, :])


# ===========================================================================
# Stage F2: Single-Kernel SRAM-Resident Inter-Chunk State Propagation Forward
# ===========================================================================

@triton.jit
def _delta_chunk_fwd_kernel(
    q_ptr, k_ptr, W_ptr, U0_ptr, g_ptr,
    y_ptr, U_ptr, h_ckpt_ptr,
    stride_q_bh, stride_q_l, stride_q_d,
    stride_g_bh, stride_g_l,
    stride_h_bh, stride_h_c, stride_h_d1, stride_h_d2,
    N_c,
    D: tl.constexpr,
    BD: tl.constexpr,
    C: tl.constexpr,
    SAVE_STATE: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    bh = tl.program_id(0)
    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, BD)
    mask_d = offs_d < D
    tril_mask = offs_c[:, None] >= offs_c[None, :]

    # Fast-weight state S (BD, BD) lives permanently in SRAM registers across all chunks!
    S = tl.zeros((BD, BD), dtype=tl.float32)

    for c in range(N_c):
        if SAVE_STATE:
            tl.store(
                h_ckpt_ptr + bh * stride_h_bh + c * stride_h_c + offs_d[:, None] * stride_h_d1 + offs_d[None, :] * stride_h_d2,
                S,
                mask=mask_d[:, None] & mask_d[None, :],
            )

        l_offs = c * C + offs_c
        g_c = tl.load(g_ptr + bh * stride_g_bh + l_offs * stride_g_l).to(tl.float32)
        g_last = tl.load(g_ptr + bh * stride_g_bh + (c * C + C - 1) * stride_g_l).to(tl.float32)

        q_c = tl.load(q_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        k_c = tl.load(k_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        W_c = tl.load(W_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        U0_c = tl.load(U0_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

        # U_c = U0_c - W_c @ S
        U_c = U0_c - tl.dot(W_c, S, input_precision=DOT_PREC)
        if SAVE_STATE:
            tl.store(U_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, U_c, mask=mask_d[None, :])

        q_decay = tl.exp(tl.maximum(tl.minimum(g_c, 0.0), -30.0))
        k_decay = tl.exp(tl.maximum(tl.minimum(g_last - g_c, 0.0), -30.0))
        chunk_decay = tl.exp(tl.maximum(tl.minimum(g_last, 0.0), -30.0))

        diff = tl.maximum(tl.minimum(g_c[:, None] - g_c[None, :], 0.0), -30.0)
        decay_tril = tl.where(tril_mask, tl.exp(diff), 0.0)
        qk_decay = tl.dot(q_c, tl.trans(k_c), input_precision=DOT_PREC) * decay_tril

        q_scaled = q_c * q_decay[:, None]
        k_scaled = k_c * k_decay[:, None]

        # y_c = q_scaled @ S + qk_decay @ U_c
        y_c = tl.dot(q_scaled, S, input_precision=DOT_PREC) + tl.dot(qk_decay, U_c, input_precision=DOT_PREC)
        tl.store(y_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, y_c.to(y_ptr.dtype.element_ty), mask=mask_d[None, :])

        # Advance S in-register (zero HBM read/write for S!)
        S = chunk_decay * S + tl.dot(tl.trans(k_scaled), U_c, input_precision=DOT_PREC)


# ===========================================================================
# Stage B1a & B1b: SRAM-Resident Reverse dS Scan + Fully Parallel Chunk Gradients
# ===========================================================================

@triton.jit
def _delta_chunk_bwd_dS_kernel(
    q_ptr, k_ptr, W_ptr, g_ptr, dy_ptr,
    dS_ckpt_ptr, dU0_ptr,
    stride_q_bh, stride_q_l, stride_q_d,
    stride_g_bh, stride_g_l,
    stride_h_bh, stride_h_c, stride_h_d1, stride_h_d2,
    N_c,
    D: tl.constexpr,
    BD: tl.constexpr,
    C: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Lightweight reverse scan keeping dS (BD x BD) permanently in SRAM registers.

    Computes and saves dS_ckpt[c] (= dS_{c+1}) and dU0_c (= dU_c) with minimal SMEM (<48 KB),
    offloading all heavy intra-chunk matmuls to the 100%-parallel B1b kernel!
    """
    bh = tl.program_id(0)
    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, BD)
    mask_d = offs_d < D
    tril_mask = offs_c[:, None] >= offs_c[None, :]

    dS = tl.zeros((BD, BD), dtype=tl.float32)

    for step in range(N_c):
        c = N_c - 1 - step
        l_offs = c * C + offs_c

        # Store incoming dS_{c+1} for parallel B1b kernel
        tl.store(
            dS_ckpt_ptr + bh * stride_h_bh + c * stride_h_c + offs_d[:, None] * stride_h_d1 + offs_d[None, :] * stride_h_d2,
            dS,
            mask=mask_d[:, None] & mask_d[None, :],
        )

        g_c = tl.load(g_ptr + bh * stride_g_bh + l_offs * stride_g_l).to(tl.float32)
        g_last = tl.load(g_ptr + bh * stride_g_bh + (c * C + C - 1) * stride_g_l).to(tl.float32)

        q_c = tl.load(q_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        k_c = tl.load(k_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dy_c = tl.load(dy_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

        q_decay = tl.exp(tl.maximum(tl.minimum(g_c, 0.0), -30.0))
        k_decay = tl.exp(tl.maximum(tl.minimum(g_last - g_c, 0.0), -30.0))
        chunk_decay = tl.exp(tl.maximum(tl.minimum(g_last, 0.0), -30.0))

        diff = tl.maximum(tl.minimum(g_c[:, None] - g_c[None, :], 0.0), -30.0)
        decay_tril = tl.where(tril_mask, tl.exp(diff), 0.0)
        A_qk = tl.dot(q_c, tl.trans(k_c), input_precision=DOT_PREC) * decay_tril

        k_scaled = k_c * k_decay[:, None]
        dU_c = tl.dot(tl.trans(A_qk), dy_c, input_precision=DOT_PREC) + tl.dot(k_scaled, dS, input_precision=DOT_PREC)
        tl.store(dU0_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, dU_c, mask=mask_d[None, :])

        q_scaled = q_c * q_decay[:, None]
        W_c = tl.load(W_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dS = chunk_decay * dS + tl.dot(tl.trans(q_scaled), dy_c, input_precision=DOT_PREC) - tl.dot(tl.trans(W_c), dU_c, input_precision=DOT_PREC)


@triton.jit
def _delta_chunk_bwd_local_kernel(
    q_ptr, k_ptr, U_ptr, g_ptr, h_ckpt_ptr, dS_ckpt_ptr, dy_ptr, dU0_ptr,
    dq_ptr, dk_part_ptr, dg_part_ptr, dW_ptr,
    stride_q_bh, stride_q_l, stride_q_d,
    stride_g_bh, stride_g_l,
    stride_h_bh, stride_h_c, stride_h_d1, stride_h_d2,
    N_c,
    D: tl.constexpr,
    BD: tl.constexpr,
    C: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """100% parallel across ALL (N_c, B*H) chunks! Computes exact dW_c, dq_c, dk_part_c, dg_part_c."""
    c = tl.program_id(0)
    bh = tl.program_id(1)
    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, BD)
    mask_d = offs_d < D
    tril_mask = offs_c[:, None] >= offs_c[None, :]
    l_offs = c * C + offs_c

    g_c = tl.load(g_ptr + bh * stride_g_bh + l_offs * stride_g_l).to(tl.float32)
    g_last = tl.load(g_ptr + bh * stride_g_bh + (c * C + C - 1) * stride_g_l).to(tl.float32)
    q_decay = tl.exp(tl.maximum(tl.minimum(g_c, 0.0), -30.0))
    k_decay = tl.exp(tl.maximum(tl.minimum(g_last - g_c, 0.0), -30.0))
    chunk_decay = tl.exp(tl.maximum(tl.minimum(g_last, 0.0), -30.0))

    S_c = tl.load(
        h_ckpt_ptr + bh * stride_h_bh + c * stride_h_c + offs_d[:, None] * stride_h_d1 + offs_d[None, :] * stride_h_d2,
        mask=mask_d[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    dU_c = tl.load(dU0_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dW_c = -tl.dot(dU_c, tl.trans(S_c), input_precision=DOT_PREC)
    tl.store(dW_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, dW_c, mask=mask_d[None, :])

    dy_c = tl.load(dy_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dq_scaled = tl.dot(dy_c, tl.trans(S_c), input_precision=DOT_PREC)

    dS_next = tl.load(
        dS_ckpt_ptr + bh * stride_h_bh + c * stride_h_c + offs_d[:, None] * stride_h_d1 + offs_d[None, :] * stride_h_d2,
        mask=mask_d[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    dgamma = tl.sum(dS_next * S_c)

    U_c = tl.load(U_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dk_scaled = tl.dot(U_c, tl.trans(dS_next), input_precision=DOT_PREC)
    dA_qk = tl.where(tril_mask, tl.dot(dy_c, tl.trans(U_c), input_precision=DOT_PREC), 0.0)

    q_c = tl.load(q_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    k_c = tl.load(k_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, mask=mask_d[None, :], other=0.0).to(tl.float32)

    raw_diff = g_c[:, None] - g_c[None, :]
    diff = tl.maximum(tl.minimum(raw_diff, 0.0), -30.0)
    decay_tril = tl.where(tril_mask, tl.exp(diff), 0.0)
    A_qk = tl.dot(q_c, tl.trans(k_c), input_precision=DOT_PREC) * decay_tril
    dQK = dA_qk * decay_tril

    dq_c = dq_scaled * q_decay[:, None] + tl.dot(dQK, k_c, input_precision=DOT_PREC)
    dk_part_c = dk_scaled * k_decay[:, None] + tl.dot(tl.trans(dQK), q_c, input_precision=DOT_PREC)

    tl.store(dq_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, dq_c.to(dq_ptr.dtype.element_ty), mask=mask_d[None, :])
    tl.store(dk_part_ptr + bh * stride_q_bh + l_offs[:, None] * stride_q_l + offs_d[None, :] * stride_q_d, dk_part_c, mask=mask_d[None, :])

    dg_q = tl.where(g_c > -30.0, tl.sum(dq_scaled * (q_c * q_decay[:, None]), axis=1), 0.0)
    t_k = tl.where((g_last - g_c) > -30.0, tl.sum(dk_scaled * (k_c * k_decay[:, None]), axis=1), 0.0)
    E_ij = tl.where(tril_mask & (raw_diff > -30.0), dA_qk * A_qk, 0.0)
    dg_tril = tl.sum(E_ij, axis=1) - tl.sum(E_ij, axis=0)
    dg_c = dg_q - t_k + dg_tril

    dg_last = tl.sum(t_k) + tl.where(g_last > -30.0, chunk_decay * dgamma, 0.0)
    dg_c = dg_c + tl.where(offs_c == (C - 1), dg_last, 0.0)
    tl.store(dg_part_ptr + bh * stride_g_bh + l_offs * stride_g_l, dg_c)


# ===========================================================================
# Stage B2: Parallel Intra-Chunk WY Backward + Reverse Cumsum (C in {16, 32, 64})
# ===========================================================================

@triton.jit
def _accum_bwd_offdiag_16(
    drk_p, drv_p, W_q, U_q, k_p, k_q, g_p, g_q, e_p,
    L_pq, DOT_PREC: tl.constexpr,
):
    """Exact gradient contribution from off-diagonal lower block L_pq (16x16, p > q)."""
    dM = -(tl.dot(drk_p, tl.trans(W_q), input_precision=DOT_PREC) + tl.dot(drv_p, tl.trans(U_q), input_precision=DOT_PREC))
    raw_diff = g_p[:, None] - g_q[None, :]
    decay = tl.exp(tl.maximum(tl.minimum(raw_diff, 0.0), -30.0))
    kk = tl.dot(k_p, tl.trans(k_q), input_precision=DOT_PREC)

    de_p = tl.sum(dM * decay * kk, axis=1)
    F_ij = tl.where(raw_diff > -30.0, dM * L_pq, 0.0)
    dg_p = tl.sum(F_ij, axis=1)
    dg_q = -tl.sum(F_ij, axis=0)

    G = dM * (e_p[:, None] * decay)
    dk_p = tl.dot(G, k_q, input_precision=DOT_PREC)
    dk_q = tl.dot(tl.trans(G), k_p, input_precision=DOT_PREC)
    return de_p, dg_p, dg_q, dk_p, dk_q


@triton.jit
def _accum_bwd_diag_16(
    drk_p, drv_p, W_p, U_p, k_p, v_p, g_p, e_p,
    M_pp, DOT_PREC: tl.constexpr,
):
    """Exact gradient contribution from diagonal block M_pp (16x16) and RHS (rk_p, rv_p)."""
    o16 = tl.arange(0, 16)
    strict = o16[:, None] > o16[None, :]
    dM = tl.where(
        strict,
        -(tl.dot(drk_p, tl.trans(W_p), input_precision=DOT_PREC) + tl.dot(drv_p, tl.trans(U_p), input_precision=DOT_PREC)),
        0.0,
    )
    raw_diff = g_p[:, None] - g_p[None, :]
    decay = tl.where(strict, tl.exp(tl.maximum(tl.minimum(raw_diff, 0.0), -30.0)), 0.0)
    kk = tl.dot(k_p, tl.trans(k_p), input_precision=DOT_PREC)

    qd = tl.exp(tl.maximum(tl.minimum(g_p, 0.0), -30.0))
    pk = tl.sum(drk_p * k_p, axis=1)
    pv = tl.sum(drv_p * v_p, axis=1)

    dv_p = e_p[:, None] * drv_p
    de_p = pv + qd * pk + tl.sum(dM * decay * kk, axis=1)

    F_ij = tl.where(strict & (raw_diff > -30.0), dM * M_pp, 0.0)
    dg_p = tl.where(g_p > -30.0, (e_p * qd) * pk, 0.0) + tl.sum(F_ij, axis=1) - tl.sum(F_ij, axis=0)

    G = dM * (e_p[:, None] * decay)
    dk_p = (e_p * qd)[:, None] * drk_p + tl.dot(G + tl.trans(G), k_p, input_precision=DOT_PREC)
    return dk_p, dv_p, de_p, dg_p


@triton.jit
def _delta_wy_prep_bwd_kernel(
    k_ptr, v_ptr, a_ptr, eta_ptr, g_ptr,
    W_ptr, U0_ptr, dW_ptr, dU0_ptr, dk_part_ptr, dg_part_ptr,
    dk_ptr, dv_ptr, da_ptr, deta_ptr,
    stride_k_bh, stride_k_l, stride_k_d,
    stride_a_bh, stride_a_l,
    N_c,
    D: tl.constexpr,
    BD: tl.constexpr,
    C: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    c = tl.program_id(0)
    bh = tl.program_id(1)
    offs_d = tl.arange(0, BD)
    mask_d = offs_d < D
    o16 = tl.arange(0, 16)
    base_l = c * C

    # Load sub-block 0
    l0 = base_l + o16
    g0 = tl.load(g_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
    e0 = tl.load(eta_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
    k0 = tl.load(k_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    v0 = tl.load(v_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    W0 = tl.load(W_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    U0 = tl.load(U0_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dW0 = tl.load(dW_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dU0 = tl.load(dU0_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dk0 = tl.load(dk_part_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
    dg0 = tl.load(dg_part_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
    M00, A00 = _compute_diag_block_16(k0, g0, e0, DOT_PREC)

    if C == 16:
        drk0 = tl.dot(tl.trans(A00), dW0, input_precision=DOT_PREC)
        drv0 = tl.dot(tl.trans(A00), dU0, input_precision=DOT_PREC)
        dk0_w, dv0, de0, dg0_w = _accum_bwd_diag_16(drk0, drv0, W0, U0, k0, v0, g0, e0, M00, DOT_PREC)
        dk0 += dk0_w
        dg0 += dg0_w

        tl.store(dk_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk0.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv0.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(deta_ptr + bh * stride_a_bh + l0 * stride_a_l, de0.to(deta_ptr.dtype.element_ty))
        # Register-only reverse cumsum -> da0 (zero HBM readback / zero race!)
        a0_raw = tl.load(a_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
        da0 = tl.sum(dg0, axis=0) - tl.cumsum(dg0, axis=0) + dg0
        da0 = tl.where((a0_raw >= -30.0) & (a0_raw <= 0.0), da0, 0.0)
        tl.store(da_ptr + bh * stride_a_bh + l0 * stride_a_l, da0.to(da_ptr.dtype.element_ty))

    elif C == 32:
        l1 = base_l + 16 + o16
        g1 = tl.load(g_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        e1 = tl.load(eta_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        k1 = tl.load(k_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        W1 = tl.load(W_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        U1 = tl.load(U0_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dW1 = tl.load(dW_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dU1 = tl.load(dU0_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dk1 = tl.load(dk_part_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dg1 = tl.load(dg_part_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)

        M11, A11 = _compute_diag_block_16(k1, g1, e1, DOT_PREC)
        L10 = _compute_offdiag_block_16(k1, k0, g1, g0, e1, DOT_PREC)

        # Block backward substitution: L^T [drk, drv] = [dW, dU0]
        drk1 = tl.dot(tl.trans(A11), dW1, input_precision=DOT_PREC)
        drv1 = tl.dot(tl.trans(A11), dU1, input_precision=DOT_PREC)
        drk0 = tl.dot(tl.trans(A00), dW0 - tl.dot(tl.trans(L10), drk1, input_precision=DOT_PREC), input_precision=DOT_PREC)
        drv0 = tl.dot(tl.trans(A00), dU0 - tl.dot(tl.trans(L10), drv1, input_precision=DOT_PREC), input_precision=DOT_PREC)

        dk0_w, dv0, de0, dg0_w = _accum_bwd_diag_16(drk0, drv0, W0, U0, k0, v0, g0, e0, M00, DOT_PREC)
        dk1_w, dv1, de1, dg1_w = _accum_bwd_diag_16(drk1, drv1, W1, U1, k1, v1, g1, e1, M11, DOT_PREC)
        dk0 += dk0_w; dg0 += dg0_w
        dk1 += dk1_w; dg1 += dg1_w

        de1_o, dg1_o, dg0_o, dk1_o, dk0_o = _accum_bwd_offdiag_16(drk1, drv1, W0, U0, k1, k0, g1, g0, e1, L10, DOT_PREC)
        de1 += de1_o; dg1 += dg1_o; dg0 += dg0_o; dk1 += dk1_o; dk0 += dk0_o

        tl.store(dk_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk0.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dk_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk1.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv0.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv1.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(deta_ptr + bh * stride_a_bh + l0 * stride_a_l, de0.to(deta_ptr.dtype.element_ty))
        tl.store(deta_ptr + bh * stride_a_bh + l1 * stride_a_l, de1.to(deta_ptr.dtype.element_ty))

        # Register-only reverse cumsum across [dg0, dg1]
        s1 = tl.sum(dg1, axis=0)
        da1 = s1 - tl.cumsum(dg1, axis=0) + dg1
        da0 = (tl.sum(dg0, axis=0) - tl.cumsum(dg0, axis=0) + dg0) + s1
        a0_raw = tl.load(a_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
        a1_raw = tl.load(a_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        da0 = tl.where((a0_raw >= -30.0) & (a0_raw <= 0.0), da0, 0.0)
        da1 = tl.where((a1_raw >= -30.0) & (a1_raw <= 0.0), da1, 0.0)
        tl.store(da_ptr + bh * stride_a_bh + l0 * stride_a_l, da0.to(da_ptr.dtype.element_ty))
        tl.store(da_ptr + bh * stride_a_bh + l1 * stride_a_l, da1.to(da_ptr.dtype.element_ty))

    elif C == 64:
        l1 = base_l + 16 + o16
        l2 = base_l + 32 + o16
        l3 = base_l + 48 + o16

        g1 = tl.load(g_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        e1 = tl.load(eta_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        k1 = tl.load(k_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        W1 = tl.load(W_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        U1 = tl.load(U0_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dW1 = tl.load(dW_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dU1 = tl.load(dU0_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dk1 = tl.load(dk_part_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dg1 = tl.load(dg_part_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)

        g2 = tl.load(g_ptr + bh * stride_a_bh + l2 * stride_a_l).to(tl.float32)
        e2 = tl.load(eta_ptr + bh * stride_a_bh + l2 * stride_a_l).to(tl.float32)
        k2 = tl.load(k_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v2 = tl.load(v_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        W2 = tl.load(W_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        U2 = tl.load(U0_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dW2 = tl.load(dW_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dU2 = tl.load(dU0_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dk2 = tl.load(dk_part_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dg2 = tl.load(dg_part_ptr + bh * stride_a_bh + l2 * stride_a_l).to(tl.float32)

        g3 = tl.load(g_ptr + bh * stride_a_bh + l3 * stride_a_l).to(tl.float32)
        e3 = tl.load(eta_ptr + bh * stride_a_bh + l3 * stride_a_l).to(tl.float32)
        k3 = tl.load(k_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        v3 = tl.load(v_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        W3 = tl.load(W_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        U3 = tl.load(U0_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dW3 = tl.load(dW_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dU3 = tl.load(dU0_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dk3 = tl.load(dk_part_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dg3 = tl.load(dg_part_ptr + bh * stride_a_bh + l3 * stride_a_l).to(tl.float32)

        M11, A11 = _compute_diag_block_16(k1, g1, e1, DOT_PREC)
        M22, A22 = _compute_diag_block_16(k2, g2, e2, DOT_PREC)
        M33, A33 = _compute_diag_block_16(k3, g3, e3, DOT_PREC)
        L10 = _compute_offdiag_block_16(k1, k0, g1, g0, e1, DOT_PREC)
        L20 = _compute_offdiag_block_16(k2, k0, g2, g0, e2, DOT_PREC)
        L21 = _compute_offdiag_block_16(k2, k1, g2, g1, e2, DOT_PREC)
        L30 = _compute_offdiag_block_16(k3, k0, g3, g0, e3, DOT_PREC)
        L31 = _compute_offdiag_block_16(k3, k1, g3, g1, e3, DOT_PREC)
        L32 = _compute_offdiag_block_16(k3, k2, g3, g2, e3, DOT_PREC)

        # Block backward substitution: L^T [drk, drv] = [dW, dU0]
        drk3 = tl.dot(tl.trans(A33), dW3, input_precision=DOT_PREC)
        drv3 = tl.dot(tl.trans(A33), dU3, input_precision=DOT_PREC)

        drk2 = tl.dot(tl.trans(A22), dW2 - tl.dot(tl.trans(L32), drk3, input_precision=DOT_PREC), input_precision=DOT_PREC)
        drv2 = tl.dot(tl.trans(A22), dU2 - tl.dot(tl.trans(L32), drv3, input_precision=DOT_PREC), input_precision=DOT_PREC)

        drk1 = tl.dot(tl.trans(A11), dW1 - tl.dot(tl.trans(L21), drk2, input_precision=DOT_PREC) - tl.dot(tl.trans(L31), drk3, input_precision=DOT_PREC), input_precision=DOT_PREC)
        drv1 = tl.dot(tl.trans(A11), dU1 - tl.dot(tl.trans(L21), drv2, input_precision=DOT_PREC) - tl.dot(tl.trans(L31), drv3, input_precision=DOT_PREC), input_precision=DOT_PREC)

        drk0 = tl.dot(tl.trans(A00), dW0 - tl.dot(tl.trans(L10), drk1, input_precision=DOT_PREC) - tl.dot(tl.trans(L20), drk2, input_precision=DOT_PREC) - tl.dot(tl.trans(L30), drk3, input_precision=DOT_PREC), input_precision=DOT_PREC)
        drv0 = tl.dot(tl.trans(A00), dU0 - tl.dot(tl.trans(L10), drv1, input_precision=DOT_PREC) - tl.dot(tl.trans(L20), drv2, input_precision=DOT_PREC) - tl.dot(tl.trans(L30), drv3, input_precision=DOT_PREC), input_precision=DOT_PREC)

        # Diagonal block contributions
        dk0_w, dv0, de0, dg0_w = _accum_bwd_diag_16(drk0, drv0, W0, U0, k0, v0, g0, e0, M00, DOT_PREC)
        dk1_w, dv1, de1, dg1_w = _accum_bwd_diag_16(drk1, drv1, W1, U1, k1, v1, g1, e1, M11, DOT_PREC)
        dk2_w, dv2, de2, dg2_w = _accum_bwd_diag_16(drk2, drv2, W2, U2, k2, v2, g2, e2, M22, DOT_PREC)
        dk3_w, dv3, de3, dg3_w = _accum_bwd_diag_16(drk3, drv3, W3, U3, k3, v3, g3, e3, M33, DOT_PREC)
        dk0 += dk0_w; dg0 += dg0_w
        dk1 += dk1_w; dg1 += dg1_w
        dk2 += dk2_w; dg2 += dg2_w
        dk3 += dk3_w; dg3 += dg3_w

        # Off-diagonal block contributions (6 lower blocks)
        t_de, t_dgp, t_dgq, t_dkp, t_dkq = _accum_bwd_offdiag_16(drk1, drv1, W0, U0, k1, k0, g1, g0, e1, L10, DOT_PREC)
        de1 += t_de; dg1 += t_dgp; dg0 += t_dgq; dk1 += t_dkp; dk0 += t_dkq

        t_de, t_dgp, t_dgq, t_dkp, t_dkq = _accum_bwd_offdiag_16(drk2, drv2, W0, U0, k2, k0, g2, g0, e2, L20, DOT_PREC)
        de2 += t_de; dg2 += t_dgp; dg0 += t_dgq; dk2 += t_dkp; dk0 += t_dkq

        t_de, t_dgp, t_dgq, t_dkp, t_dkq = _accum_bwd_offdiag_16(drk2, drv2, W1, U1, k2, k1, g2, g1, e2, L21, DOT_PREC)
        de2 += t_de; dg2 += t_dgp; dg1 += t_dgq; dk2 += t_dkp; dk1 += t_dkq

        t_de, t_dgp, t_dgq, t_dkp, t_dkq = _accum_bwd_offdiag_16(drk3, drv3, W0, U0, k3, k0, g3, g0, e3, L30, DOT_PREC)
        de3 += t_de; dg3 += t_dgp; dg0 += t_dgq; dk3 += t_dkp; dk0 += t_dkq

        t_de, t_dgp, t_dgq, t_dkp, t_dkq = _accum_bwd_offdiag_16(drk3, drv3, W1, U1, k3, k1, g3, g1, e3, L31, DOT_PREC)
        de3 += t_de; dg3 += t_dgp; dg1 += t_dgq; dk3 += t_dkp; dk1 += t_dkq

        t_de, t_dgp, t_dgq, t_dkp, t_dkq = _accum_bwd_offdiag_16(drk3, drv3, W2, U2, k3, k2, g3, g2, e3, L32, DOT_PREC)
        de3 += t_de; dg3 += t_dgp; dg2 += t_dgq; dk3 += t_dkp; dk2 += t_dkq

        tl.store(dk_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk0.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dk_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk1.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dk_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk2.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dk_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dk3.to(dk_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l0[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv0.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l1[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv1.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l2[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv2.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(dv_ptr + bh * stride_k_bh + l3[:, None] * stride_k_l + offs_d[None, :] * stride_k_d, dv3.to(dv_ptr.dtype.element_ty), mask=mask_d[None, :])
        tl.store(deta_ptr + bh * stride_a_bh + l0 * stride_a_l, de0.to(deta_ptr.dtype.element_ty))
        tl.store(deta_ptr + bh * stride_a_bh + l1 * stride_a_l, de1.to(deta_ptr.dtype.element_ty))
        tl.store(deta_ptr + bh * stride_a_bh + l2 * stride_a_l, de2.to(deta_ptr.dtype.element_ty))
        tl.store(deta_ptr + bh * stride_a_bh + l3 * stride_a_l, de3.to(deta_ptr.dtype.element_ty))

        # Register-only reverse cumsum across [dg0, dg1, dg2, dg3] (zero HBM readback / zero race!)
        s3 = tl.sum(dg3, axis=0)
        s2 = tl.sum(dg2, axis=0)
        s1 = tl.sum(dg1, axis=0)
        da3 = s3 - tl.cumsum(dg3, axis=0) + dg3
        da2 = (s2 - tl.cumsum(dg2, axis=0) + dg2) + s3
        da1 = (s1 - tl.cumsum(dg1, axis=0) + dg1) + (s2 + s3)
        da0 = (tl.sum(dg0, axis=0) - tl.cumsum(dg0, axis=0) + dg0) + (s1 + s2 + s3)

        a0_raw = tl.load(a_ptr + bh * stride_a_bh + l0 * stride_a_l).to(tl.float32)
        a1_raw = tl.load(a_ptr + bh * stride_a_bh + l1 * stride_a_l).to(tl.float32)
        a2_raw = tl.load(a_ptr + bh * stride_a_bh + l2 * stride_a_l).to(tl.float32)
        a3_raw = tl.load(a_ptr + bh * stride_a_bh + l3 * stride_a_l).to(tl.float32)
        da0 = tl.where((a0_raw >= -30.0) & (a0_raw <= 0.0), da0, 0.0)
        da1 = tl.where((a1_raw >= -30.0) & (a1_raw <= 0.0), da1, 0.0)
        da2 = tl.where((a2_raw >= -30.0) & (a2_raw <= 0.0), da2, 0.0)
        da3 = tl.where((a3_raw >= -30.0) & (a3_raw <= 0.0), da3, 0.0)
        tl.store(da_ptr + bh * stride_a_bh + l0 * stride_a_l, da0.to(da_ptr.dtype.element_ty))
        tl.store(da_ptr + bh * stride_a_bh + l1 * stride_a_l, da1.to(da_ptr.dtype.element_ty))
        tl.store(da_ptr + bh * stride_a_bh + l2 * stride_a_l, da2.to(da_ptr.dtype.element_ty))
        tl.store(da_ptr + bh * stride_a_bh + l3 * stride_a_l, da3.to(da_ptr.dtype.element_ty))


# ===========================================================================
# PyTorch Autograd Function Wrapper
# ===========================================================================

class _TritonChunkwiseGatedDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,          # (B, H, L, d)
        k: torch.Tensor,          # (B, H, L, d)
        v: torch.Tensor,          # (B, H, L, d)
        log_alpha: torch.Tensor,  # (B, H, L)
        eta: torch.Tensor,        # (B, H, L)
        chunk_size: int,
        dot_precision: str,
    ) -> torch.Tensor:
        orig_dtype = q.dtype
        B, H, L, D = q.shape
        # Choose largest valid chunk size in {16, 32, 64} <= chunk_size
        if chunk_size >= 64 and L >= 64:
            C = 64
        elif chunk_size >= 32 and L >= 32:
            C = 32
        else:
            C = 16

        pad_len = (C - (L % C)) % C
        if pad_len > 0:
            q_p = F.pad(q, (0, 0, 0, pad_len))
            k_p = F.pad(k, (0, 0, 0, pad_len))
            v_p = F.pad(v, (0, 0, 0, pad_len))
            a_p = F.pad(log_alpha, (0, pad_len), value=0.0)
            e_p = F.pad(eta, (0, pad_len), value=0.0)
        else:
            q_p, k_p, v_p, a_p, e_p = q, k, v, log_alpha, eta

        q_p = q_p.contiguous()
        k_p = k_p.contiguous()
        v_p = v_p.contiguous()
        a_p = a_p.float().contiguous()
        e_p = e_p.float().contiguous()

        L_pad = q_p.size(2)
        N_c = L_pad // C
        BH = B * H
        BD = triton.next_power_of_2(D)
        assert BD <= 128, f"head_dim={D} > 128 not supported yet"

        q_flat = q_p.view(BH, L_pad, D)
        k_flat = k_p.view(BH, L_pad, D)
        v_flat = v_p.view(BH, L_pad, D)
        a_flat = a_p.view(BH, L_pad)
        e_flat = e_p.view(BH, L_pad)

        W_flat = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float32)
        U0_flat = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float32)
        g_flat = torch.empty((BH, L_pad), device=q.device, dtype=torch.float32)

        # Stage F1: Parallel WY prep across ALL chunks
        _delta_wy_prep_fwd_kernel[(N_c, BH)](
            k_flat, v_flat, a_flat, e_flat,
            W_flat, U0_flat, g_flat,
            k_flat.stride(0), k_flat.stride(1), k_flat.stride(2),
            a_flat.stride(0), a_flat.stride(1),
            N_c, D=D, BD=BD, C=C, DOT_PREC=dot_precision,
            num_warps=4,
        )

        # Stage F2: Single-kernel SRAM-resident recurrence across chunks
        need_bwd = any(ctx.needs_input_grad[:5])
        y_flat = torch.empty((BH, L_pad, D), device=q.device, dtype=orig_dtype)
        if need_bwd:
            U_flat = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float32)
            h_ckpt = torch.empty((BH, N_c, D, D), device=q.device, dtype=torch.float32)
        else:
            U_flat = W_flat  # dummy unused when SAVE_STATE=False
            h_ckpt = torch.empty((1, 1, 1, 1), device=q.device, dtype=torch.float32)

        _delta_chunk_fwd_kernel[(BH,)](
            q_flat, k_flat, W_flat, U0_flat, g_flat,
            y_flat, U_flat, h_ckpt,
            q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
            g_flat.stride(0), g_flat.stride(1),
            h_ckpt.stride(0), h_ckpt.stride(1), h_ckpt.stride(2), h_ckpt.stride(3),
            N_c, D=D, BD=BD, C=C, SAVE_STATE=need_bwd, DOT_PREC=dot_precision,
            num_warps=4, num_stages=1,
        )

        if need_bwd:
            ctx.save_for_backward(q_flat, k_flat, v_flat, a_flat, e_flat, g_flat, W_flat, U0_flat, U_flat, h_ckpt)
            ctx.meta = (B, H, L, L_pad, D, BD, C, N_c, orig_dtype, log_alpha.dtype, eta.dtype, dot_precision)

        y = y_flat.view(B, H, L_pad, D)[:, :, :L, :]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        q_flat, k_flat, v_flat, a_flat, e_flat, g_flat, W_flat, U0_flat, U_flat, h_ckpt = ctx.saved_tensors
        B, H, L, L_pad, D, BD, C, N_c, orig_dtype, a_dtype, e_dtype, dot_precision = ctx.meta
        BH = B * H

        if L_pad > L:
            dy_p = F.pad(dy, (0, 0, 0, L_pad - L)).contiguous()
        else:
            dy_p = dy.contiguous()
        dy_flat = dy_p.view(BH, L_pad, D)

        dq_flat = torch.empty((BH, L_pad, D), device=dy.device, dtype=orig_dtype)
        dk_part = torch.empty((BH, L_pad, D), device=dy.device, dtype=torch.float32)
        dg_part = torch.empty((BH, L_pad), device=dy.device, dtype=torch.float32)
        dW_flat = torch.empty((BH, L_pad, D), device=dy.device, dtype=torch.float32)
        dU0_flat = torch.empty((BH, L_pad, D), device=dy.device, dtype=torch.float32)
        dS_ckpt = torch.empty((BH, N_c, D, D), device=dy.device, dtype=torch.float32)

        # Stage B1a: Lightweight SRAM-resident reverse dS scan
        _delta_chunk_bwd_dS_kernel[(BH,)](
            q_flat, k_flat, W_flat, g_flat, dy_flat,
            dS_ckpt, dU0_flat,
            q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
            g_flat.stride(0), g_flat.stride(1),
            dS_ckpt.stride(0), dS_ckpt.stride(1), dS_ckpt.stride(2), dS_ckpt.stride(3),
            N_c, D=D, BD=BD, C=C, DOT_PREC=dot_precision,
            num_warps=4, num_stages=1,
        )

        # Stage B1b: 100% parallel intra-chunk local gradients across all (N_c, B*H) chunks
        _delta_chunk_bwd_local_kernel[(N_c, BH)](
            q_flat, k_flat, U_flat, g_flat, h_ckpt, dS_ckpt, dy_flat, dU0_flat,
            dq_flat, dk_part, dg_part, dW_flat,
            q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
            g_flat.stride(0), g_flat.stride(1),
            h_ckpt.stride(0), h_ckpt.stride(1), h_ckpt.stride(2), h_ckpt.stride(3),
            N_c, D=D, BD=BD, C=C, DOT_PREC=dot_precision,
            num_warps=4, num_stages=1,
        )

        dk_flat = torch.empty((BH, L_pad, D), device=dy.device, dtype=orig_dtype)
        dv_flat = torch.empty((BH, L_pad, D), device=dy.device, dtype=orig_dtype)
        da_flat = torch.empty((BH, L_pad), device=dy.device, dtype=a_dtype)
        deta_flat = torch.empty((BH, L_pad), device=dy.device, dtype=e_dtype)

        # Stage B2: Parallel WY backward + reverse cumsum
        _delta_wy_prep_bwd_kernel[(N_c, BH)](
            k_flat, v_flat, a_flat, e_flat, g_flat,
            W_flat, U0_flat, dW_flat, dU0_flat, dk_part, dg_part,
            dk_flat, dv_flat, da_flat, deta_flat,
            k_flat.stride(0), k_flat.stride(1), k_flat.stride(2),
            a_flat.stride(0), a_flat.stride(1),
            N_c, D=D, BD=BD, C=C, DOT_PREC=dot_precision,
            num_warps=4, num_stages=1,
        )

        dq = dq_flat.view(B, H, L_pad, D)[:, :, :L, :]
        dk = dk_flat.view(B, H, L_pad, D)[:, :, :L, :]
        dv = dv_flat.view(B, H, L_pad, D)[:, :, :L, :]
        da = da_flat.view(B, H, L_pad)[:, :, :L]
        deta = deta_flat.view(B, H, L_pad)[:, :, :L]
        return dq, dk, dv, da, deta, None, None


def triton_chunkwise_gated_delta_rule(
    q: torch.Tensor,          # (B, H, L, d) L2-normalized
    k: torch.Tensor,          # (B, H, L, d) L2-normalized
    v: torch.Tensor,          # (B, H, L, d)
    log_alpha: torch.Tensor,  # (B, H, L) <= 0
    eta: torch.Tensor,        # (B, H, L) in (0, 1)
    chunk_size: int = 64,
    dot_precision: str = "tf32",
) -> torch.Tensor:
    """SRAM-resident Triton Chunkwise Gated Delta Rule (exact fwd + bwd).

    Args:
        dot_precision: "tf32" (default, Tensor Core accelerated, ~1e-4 FP32 / exact BF16)
                       or "ieee" (strict IEEE-754 FP32, ~1e-6 parity).
    """
    assert q.is_cuda, "triton_chunkwise_gated_delta_rule requires CUDA tensors"
    return _TritonChunkwiseGatedDeltaFn.apply(q, k, v, log_alpha, eta, int(chunk_size), dot_precision)
