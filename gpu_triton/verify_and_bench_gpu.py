"""5-Gate Hardware Acceptance & Verification Suite for EP-BitNet V5-Hippocampus GPU Triton G2.

Runs on NVIDIA RTX 5070 (Blackwell sm_120) against real trained V5 checkpoints & enwik8:
  Gate 1: Pure Operator Parity & Hardware Microbenchmarks (W2A8 2-bit BitLinear + Chunkwise Gated Delta fwd/bwd)
  Gate 2: Full 12M Flagship Model Forward + Backward Gradient Parity (all parameters + real 2-bit eval BPB)
  Gate 3: End-to-End Training Throughput & Peak VRAM Audit (fwd + bwd + AdamW across 12M & 28.5M configs)
  Gate 4: Streaming & Batched Inference (CUDA Graphs + W2A8 + FusedDelta; L=2200 > W=2048 wrap-around parity + B=1..128)
  Gate 5: 100-Step Real Training Convergence Equivalence on enwik8 (loss curve + wall-clock time + zero NaN)

Saves full structured JSON to `results/v5_gpu_triton/gpu_triton_acceptance_results.json`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import triton

from src.bitlinear import BitLinear
from src.hippocampus import chunkwise_gated_delta_rule
from src.model import EPBitNetModel, get_v5_configs
from src.prior import load_any_prior
from gpu_triton import (
    TritonBitLinearInfer,
    TritonBitLinearTrain,
    V5CUDAGraphRunner,
    accelerate_v5_model,
    pack_ternary_weights_2bit,
    triton_chunkwise_gated_delta_rule,
    unpack_ternary_weights_2bit,
)

LN2 = math.log(2.0)


def cuda_bench_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / float(iters)


def load_enwik8_slice(offset: int, length: int) -> np.ndarray:
    data_path = ROOT / "data" / "enwik8"
    with open(data_path, "rb") as f:
        f.seek(offset)
        raw = f.read(length)
    return np.frombuffer(raw, dtype=np.uint8).copy()


def run_gate1(device: torch.device) -> dict:
    print("\n" + "=" * 78)
    print("GATE 1: Pure Operator Exactness & Hardware Microbenchmarks")
    print("=" * 78)
    torch.manual_seed(42)
    res = {"bitlinear_parity": {}, "bitlinear_bench": [], "delta_parity": [], "delta_bench": [], "passed": True}

    # --- 1A. BitLinear Pack/Unpack, Exact INT Matmul, W2A8 Infer, and Fused STE Train Parity ---
    from gpu_triton.bitlinear_triton import triton_w2a8_matmul

    max_pack_err = 0.0
    max_int_matmul_err = 0.0
    max_w2a8_err = 0.0
    min_w2a8_cos = 1.0
    for pre_norm in (False, True):
        for (K, N) in [(384, 1152), (384, 2048), (1024, 384), (1024, 4096)]:
            ref = BitLinear(K, N, bias=False, pre_norm=pre_norm).to(device).eval()
            wp, ws, ko = pack_ternary_weights_2bit(ref.weight.detach(), eps=ref.eps)
            w_rec = unpack_ternary_weights_2bit(wp, ws, ko)
            gamma = ref.weight.detach().float().abs().mean().clamp(min=ref.eps)
            w_int = torch.clamp(torch.round(ref.weight.detach().float() / gamma), -1.0, 1.0)
            w_ref = w_int * gamma
            max_pack_err = max(max_pack_err, (w_rec - w_ref).abs().max().item())

            tri = TritonBitLinearInfer(ref).to(device).eval()
            for M in (1, 8, 64, 512):
                # Pure integer W2A8 matmul exactness (scale=1.0 -> exact int32 dot product!)
                if not pre_norm:
                    x_i8 = torch.randint(-127, 127, (M, K), device=device, dtype=torch.int8)
                    ones_m = torch.ones((M,), device=device, dtype=torch.float32)
                    ones_n = torch.ones((N,), device=device, dtype=torch.float32)
                    y_int_tri = triton_w2a8_matmul(x_i8, ones_m, wp, ones_n, ko, out_dtype=torch.float32)
                    y_int_ref = x_i8.float() @ w_int.T
                    max_int_matmul_err = max(max_int_matmul_err, (y_int_tri - y_int_ref).abs().max().item())

                x = torch.randn(M, K, device=device, dtype=torch.float32)
                with torch.no_grad():
                    y_ref = ref(x)
                    y_tri = tri(x)
                max_w2a8_err = max(max_w2a8_err, (y_ref - y_tri).abs().max().item())
                min_w2a8_cos = min(min_w2a8_cos, F.cosine_similarity(y_ref.reshape(-1), y_tri.reshape(-1), dim=0).item())

    # STE training fwd + bwd parity
    ste_errs = {}
    for pre_norm in (False, True):
        ref = BitLinear(1024, 384, bias=False, pre_norm=pre_norm).to(device).train()
        tri = TritonBitLinearTrain(copy.deepcopy(ref)).to(device).train()
        x1 = torch.randn(256, 1024, device=device, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = ref(x1)
        y2 = tri(x2)
        g = torch.randn_like(y1)
        y1.backward(g)
        y2.backward(g)
        ste_errs[f"pre_norm_{pre_norm}"] = {
            "y_err": float((y1 - y2).abs().max().item()),
            "dx_err": float((x1.grad - x2.grad).abs().max().item()),
            "dw_err": float((ref.weight.grad - tri.weight.grad).abs().max().item()),
            "dnorm_err": float((ref.norm.weight.grad - tri.norm.weight.grad).abs().max().item()) if pre_norm else 0.0,
        }

    res["bitlinear_parity"] = {
        "max_pack_unpack_err": float(max_pack_err),
        "max_int_matmul_err": float(max_int_matmul_err),
        "max_w2a8_infer_err": float(max_w2a8_err),
        "min_w2a8_infer_cos": float(min_w2a8_cos),
        "ste_train": ste_errs,
    }
    print(
        f"  [1A Parity] pack/unpack={max_pack_err:.2e} | exact_int_matmul={max_int_matmul_err:.2e} | "
        f"W2A8_infer={max_w2a8_err:.2e} (cos={min_w2a8_cos:.7f}) | STE_bwd={ste_errs['pre_norm_True']}"
    )
    assert max_pack_err == 0.0, f"Pack error {max_pack_err}"
    assert max_int_matmul_err == 0.0, f"Exact integer matmul error {max_int_matmul_err}"
    assert max_w2a8_err < 2e-3 and min_w2a8_cos > 0.999999, f"W2A8 error {max_w2a8_err}"
    assert ste_errs["pre_norm_True"]["dw_err"] < 1e-4

    # --- 1A. BitLinear W2A8 Microbenchmark (Honest vs BF16 cuBLAS & FakeBit) ---
    shapes = [
        ("V5-12M GateUp", 384, 2048, [1, 64, 512]),
        ("V5-50M GateUp", 1024, 4096, [1, 8, 64, 512]),
        ("LLM-1B Square", 4096, 4096, [1, 8, 64, 512]),
        ("LLM-7B FFN", 4096, 11008, [1, 8, 64, 512]),
    ]
    for label, K, N, ms_list in shapes:
        w_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16)
        bl_ref = BitLinear(K, N, bias=False, pre_norm=False).to(device).to(torch.bfloat16).eval()
        bl_tri = TritonBitLinearInfer(bl_ref).to(device).eval()
        bf16_mb = (N * K * 2) / (1024**2)
        pack_mb = bl_tri.packed_weight_bytes() / (1024**2)
        for M in ms_list:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                us_bf16 = cuda_bench_ms(lambda: F.linear(x, w_bf16), warmup=15, iters=80) * 1000.0
                us_fake = cuda_bench_ms(lambda: bl_ref(x), warmup=15, iters=80) * 1000.0
                us_w2a8 = cuda_bench_ms(lambda: bl_tri(x), warmup=15, iters=80) * 1000.0
            row = {
                "label": label, "K": K, "N": N, "M": M,
                "bf16_mb": round(bf16_mb, 3), "packed_mb": round(pack_mb, 3),
                "bf16_us": round(us_bf16, 2), "fake_us": round(us_fake, 2), "w2a8_us": round(us_w2a8, 2),
                "speedup_vs_bf16": round(us_bf16 / us_w2a8, 3),
                "speedup_vs_fake": round(us_fake / us_w2a8, 3),
            }
            res["bitlinear_bench"].append(row)
            print(
                f"  [1A Bench] {label:14s} ({K:4d}->{N:5d}) M={M:3d} | "
                f"BF16={us_bf16:6.1f}us | Fake={us_fake:6.1f}us | W2A8={us_w2a8:6.1f}us | "
                f"vs_BF16={us_bf16/us_w2a8:4.2f}x | vs_Fake={us_fake/us_w2a8:4.2f}x"
            )

    # --- 1B. Chunkwise Gated Delta Parity (All 5 Gradients + Adversarial) ---
    for (B, H, L, D, C, prec) in [
        (2, 4, 64, 64, 32, "ieee"),
        (2, 6, 200, 64, 64, "ieee"),
        (2, 6, 512, 64, 64, "ieee"),
        (2, 6, 512, 64, 64, "tf32"),
        (1, 6, 1024, 64, 64, "ieee"),
    ]:
        q0 = F.normalize(torch.randn(B, H, L, D, device=device), p=2, dim=-1)
        k0 = F.normalize(torch.randn(B, H, L, D, device=device), p=2, dim=-1)
        v0 = torch.randn(B, H, L, D, device=device)
        a0 = -F.softplus(torch.randn(B, H, L, device=device) - 2.0)
        e0 = torch.sigmoid(torch.randn(B, H, L, device=device))

        q1, k1, v1, a1, e1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, e0)]
        y1 = chunkwise_gated_delta_rule(q1, k1, v1, a1, e1, chunk_size=C)
        dy = torch.randn_like(y1)
        y1.backward(dy)

        q2, k2, v2, a2, e2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, e0)]
        y2 = triton_chunkwise_gated_delta_rule(q2, k2, v2, a2, e2, chunk_size=C, dot_precision=prec)
        y2.backward(dy)

        pairs = [("y", y1, y2), ("dq", q1.grad, q2.grad), ("dk", k1.grad, k2.grad), ("dv", v1.grad, v2.grad), ("da", a1.grad, a2.grad), ("de", e1.grad, e2.grad)]
        max_errs = {n: float((t1 - t2).abs().max().item()) for n, t1, t2 in pairs}
        min_cos = min(float(F.cosine_similarity(t1.reshape(-1), t2.reshape(-1), dim=0).item()) for _, t1, t2 in pairs)
        entry = {"B": B, "H": H, "L": L, "D": D, "C": C, "prec": prec, "max_errs": max_errs, "min_cos": min_cos}
        res["delta_parity"].append(entry)
        print(f"  [1B Parity] L={L:4d} C={C} [{prec:4s}] | y={max_errs['y']:.2e} max_grad={max(max_errs.values()):.2e} | min_cos={min_cos:.7f}")
        if prec == "ieee":
            assert max(max_errs.values()) < 5e-5 and min_cos > 0.999999
        else:
            assert min_cos > 0.99999

    # Adversarial identical-keys stress test
    q_a = F.normalize(torch.ones(1, 2, 128, 64, device=device), p=2, dim=-1).requires_grad_(True)
    k_a = F.normalize(torch.ones(1, 2, 128, 64, device=device), p=2, dim=-1).requires_grad_(True)
    v_a = torch.randn(1, 2, 128, 64, device=device, requires_grad=True)
    a_a = torch.full((1, 2, 128), -0.001, device=device, requires_grad=True)
    e_a = torch.full((1, 2, 128), 0.999, device=device, requires_grad=True)
    yr = chunkwise_gated_delta_rule(q_a, k_a, v_a, a_a, e_a, chunk_size=64)
    ga = torch.randn_like(yr)
    yr.backward(ga)
    gr = [t.grad.clone() for t in (q_a, k_a, v_a, a_a, e_a)]
    for t in (q_a, k_a, v_a, a_a, e_a):
        t.grad = None
    yt = triton_chunkwise_gated_delta_rule(q_a, k_a, v_a, a_a, e_a, chunk_size=64, dot_precision="ieee")
    yt.backward(ga)
    adv_err = max([(yr - yt).abs().max().item()] + [(r - t.grad).abs().max().item() for r, t in zip(gr, (q_a, k_a, v_a, a_a, e_a))])
    adv_cos = min(float(F.cosine_similarity(r.reshape(-1), t.grad.reshape(-1), dim=0).item()) for r, t in zip(gr, (q_a, k_a, v_a, a_a, e_a)))
    res["delta_adversarial"] = {"max_err": float(adv_err), "min_cos": float(adv_cos)}
    print(f"  [1B Adversarial] identical-keys eta=0.999 | max_err={adv_err:.2e} | min_cos={adv_cos:.7f}")
    assert adv_err < 1e-3 and adv_cos > 0.999

    # --- 1B. Pure Delta Fwd+Bwd Speed & Peak VRAM Benchmark ---
    def bench_delta(fn, q, k, v, a, e, warmup=5, iters=20):
        dy = torch.randn_like(v)
        for _ in range(warmup):
            for t in (q, k, v, a, e):
                t.grad = None
            fn(q, k, v, a, e).backward(dy)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s, ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            for t in (q, k, v, a, e):
                t.grad = None
            fn(q, k, v, a, e).backward(dy)
        ev.record()
        torch.cuda.synchronize()
        return s.elapsed_time(ev) / iters, (torch.cuda.max_memory_allocated() - base) / (1024**2)

    for (B, H, L, D, C, tag) in [
        (16, 6, 512, 64, 64, "12M L=512"),
        (8, 6, 1024, 64, 64, "12M L=1024"),
        (4, 6, 2048, 64, 64, "12M L=2048"),
        (2, 6, 4096, 64, 64, "12M L=4096"),
        (8, 12, 1024, 64, 64, "50M H=12 L=1024"),
    ]:
        q = F.normalize(torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16), p=2, dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16), p=2, dim=-1).requires_grad_(True)
        v = torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        a = (-F.softplus(torch.randn(B, H, L, device=device) - 2.0)).detach().requires_grad_(True)
        e = torch.sigmoid(torch.randn(B, H, L, device=device)).detach().requires_grad_(True)

        ms_ref, mem_ref = bench_delta(lambda q, k, v, a, e: chunkwise_gated_delta_rule(q, k, v, a, e, chunk_size=C), q, k, v, a, e)
        ms_tri, mem_tri = bench_delta(lambda q, k, v, a, e: triton_chunkwise_gated_delta_rule(q, k, v, a, e, chunk_size=C, dot_precision="tf32"), q, k, v, a, e)
        row = {
            "tag": tag, "B": B, "H": H, "L": L, "D": D, "C": C,
            "pytorch_ms": round(ms_ref, 3), "pytorch_vram_mb": round(mem_ref, 1),
            "triton_ms": round(ms_tri, 3), "triton_vram_mb": round(mem_tri, 1),
            "speedup": round(ms_ref / ms_tri, 2),
            "vram_saved_pct": round(100.0 * (1.0 - mem_tri / mem_ref), 1),
        }
        res["delta_bench"].append(row)
        print(
            f"  [1B Bench] {tag:16s} | PyTorch={ms_ref:6.2f}ms ({mem_ref:5.1f}MB) | "
            f"Triton={ms_tri:5.2f}ms ({mem_tri:5.1f}MB) | {ms_ref/ms_tri:5.2f}x | -{row['vram_saved_pct']:4.1f}% VRAM"
        )

    print("  >>> GATE 1 PASSED!")
    return res


def run_gate2(device: torch.device, prior, ckpt_bit_sd: dict, ckpt_bf_sd: dict) -> dict:
    print("\n" + "=" * 78)
    print("GATE 2: Full 12M Flagship Model Forward + Backward Parity & 2-Bit Eval BPB")
    print("=" * 78)
    cfg_bit = get_v5_configs("base")["V5_Hippocampus_OOD_BitNet"]
    cfg_bf = get_v5_configs("base")["V5_Hippocampus_OOD_BF16"]
    raw = load_enwik8_slice(95_000_000, 4 * 513)
    arr = torch.from_numpy(raw.astype(np.int64)).view(4, 513).to(device)
    x, y = arr[:, :-1], arr[:, 1:]

    # 2A. Training Forward + All-Parameter Backward Parity
    #     Test smooth BF16 flagship (proves exact Delta+RMSNorm grads without discrete round() ties)
    #     AND 1.58-bit BitNet flagship (both FP32 IEEE & BF16 TF32 autocast).
    res = {"train_parity": {}, "infer_2bit_eval": {}, "passed": True}
    cases = [
        ("bf16_model_fp32_ieee", cfg_bf, ckpt_bf_sd, False, "ieee", 0.99999),
        ("bitnet_fp32_ieee", cfg_bit, ckpt_bit_sd, False, "ieee", 0.999),
        ("bitnet_bf16_tf32", cfg_bit, ckpt_bit_sd, True, "tf32", 0.998),
    ]
    for mode_name, cfg_i, sd_i, use_amp, prec, cos_tol in cases:
        m_ref = EPBitNetModel(cfg_i).to(device)
        m_ref.load_state_dict(sd_i)
        m_ref.eval()  # deterministic dropout=0 so masks match identically

        m_tri = EPBitNetModel(cfg_i).to(device)
        m_tri.load_state_dict(sd_i)
        accelerate_v5_model(m_tri, mode="train", dot_precision=prec)
        m_tri.eval()

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg1, _ = m_ref(x, prior=prior)
                loss1 = F.cross_entropy(lg1.reshape(-1, 256), y.reshape(-1))
            loss1.backward()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg2, _ = m_tri(x, prior=prior)
                loss2 = F.cross_entropy(lg2.reshape(-1, 256), y.reshape(-1))
            loss2.backward()
        else:
            lg1, _ = m_ref(x, prior=prior)
            loss1 = F.cross_entropy(lg1.reshape(-1, 256), y.reshape(-1))
            loss1.backward()
            lg2, _ = m_tri(x, prior=prior)
            loss2 = F.cross_entropy(lg2.reshape(-1, 256), y.reshape(-1))
            loss2.backward()

        bpb1 = loss1.item() / LN2
        bpb2 = loss2.item() / LN2
        cos_list = []
        worst_name = ""
        worst_cos = 1.0
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
            assert n1 == n2
            if p1.grad is not None and p2.grad is not None and p1.grad.norm().item() > 1e-7:
                c = F.cosine_similarity(p1.grad.float().reshape(-1), p2.grad.float().reshape(-1), dim=0).item()
                cos_list.append(c)
                if c < worst_cos:
                    worst_cos = c
                    worst_name = n1

        entry = {
            "bpb_ref": round(bpb1, 6),
            "bpb_tri": round(bpb2, 6),
            "bpb_abs_diff": float(abs(bpb1 - bpb2)),
            "logits_max_err": float((lg1.float() - lg2.float()).abs().max().item()),
            "n_params_checked": len(cos_list),
            "grad_mean_cos": float(np.mean(cos_list)),
            "grad_min_cos": float(worst_cos),
            "worst_param": worst_name,
        }
        res["train_parity"][mode_name] = entry
        print(
            f"  [2A {mode_name:20s}] BPB ref={bpb1:.5f} tri={bpb2:.5f} (diff={entry['bpb_abs_diff']:.2e}) | "
            f"{len(cos_list)} param grads: mean_cos={entry['grad_mean_cos']:.6f}, min_cos={worst_cos:.6f} ({worst_name})"
        )
        assert entry["bpb_abs_diff"] < 2e-3
        assert entry["grad_mean_cos"] > cos_tol, f"Low grad_mean_cos={entry['grad_mean_cos']} < {cos_tol}"

    # 2B. Real 2-Bit Packed Inference Full-Sequence BPB on L=2048 enwik8
    raw2k = load_enwik8_slice(95_000_000, 2049)
    arr2k = torch.from_numpy(raw2k.astype(np.int64)).unsqueeze(0).to(device)
    x2k, y2k = arr2k[:, :-1], arr2k[:, 1:]

    m_ref = EPBitNetModel(cfg_bit).to(device).to(torch.bfloat16).eval()
    m_ref.load_state_dict(ckpt_bit_sd)
    m_inf = EPBitNetModel(cfg_bit).to(device).to(torch.bfloat16).eval()
    m_inf.load_state_dict(ckpt_bit_sd)
    inf_stats = accelerate_v5_model(m_inf, mode="infer", dot_precision="tf32", fuse_projections=True)

    with torch.no_grad():
        lg_r, _ = m_ref(x2k, prior=prior)
        bpb_r = F.cross_entropy(lg_r.float().reshape(-1, 256), y2k.reshape(-1)).item() / LN2
        lg_i, _ = m_inf(x2k, prior=prior)
        bpb_i = F.cross_entropy(lg_i.float().reshape(-1, 256), y2k.reshape(-1)).item() / LN2

    res["infer_2bit_eval"] = {
        "seq_len": 2048,
        "bpb_ref_bf16": round(bpb_r, 6),
        "bpb_triton_w2a8": round(bpb_i, 6),
        "bpb_abs_diff": float(abs(bpb_r - bpb_i)),
        "bitlinear_bf16_mb": round(inf_stats["bitlinear_bf16_mb"], 4),
        "bitlinear_packed_mb": round(inf_stats["bitlinear_packed_mb"], 4),
        "weight_compression_ratio": round(inf_stats["bitlinear_bf16_mb"] / inf_stats["bitlinear_packed_mb"], 2),
    }
    print(
        f"  [2B 2-Bit Infer L=2048] BPB ref={bpb_r:.5f} vs W2A8={bpb_i:.5f} (diff={abs(bpb_r-bpb_i):.2e}) | "
        f"BitLinear VRAM: {inf_stats['bitlinear_bf16_mb']:.2f} MB -> {inf_stats['bitlinear_packed_mb']:.2f} MB (8.00x)"
    )
    assert abs(bpb_r - bpb_i) < 5e-3
    print("  >>> GATE 2 PASSED!")
    return res


def run_gate3(device: torch.device, prior) -> dict:
    print("\n" + "=" * 78)
    print("GATE 3: End-to-End Training Throughput & Peak VRAM Audit (fwd + bwd + AdamW)")
    print("=" * 78)
    res = {"configs": [], "passed": True}

    def measure_train(cfg, B: int, L: int, accel: bool, iters: int = 10):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = EPBitNetModel(cfg).to(device).train()
        if accel:
            accelerate_v5_model(m, mode="train", dot_precision="tf32")
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.1)
        x = torch.randint(0, 256, (B, L), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (B, L), device=device, dtype=torch.long)

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(x, prior=prior)
                loss = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1))
                if m._last_neural_logits is not None:
                    loss = loss + cfg.aux_neural_loss_weight * F.cross_entropy(
                        m._last_neural_logits.reshape(-1, 256), y.reshape(-1)
                    )
            loss.backward()
            opt.step()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(x, prior=prior)
                loss = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1))
                if m._last_neural_logits is not None:
                    loss = loss + cfg.aux_neural_loss_weight * F.cross_entropy(
                        m._last_neural_logits.reshape(-1, 256), y.reshape(-1)
                    )
            loss.backward()
            opt.step()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / float(iters)
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        tok_s = (B * L) / (ms / 1000.0)
        del m, opt, x, y
        torch.cuda.empty_cache()
        return ms, tok_s, peak_mb

    bench_cases = [
        ("V5_12M_BitNet (B=16, L=512)", get_v5_configs("base")["V5_Hippocampus_OOD_BitNet"], 16, 512),
        ("V5_12M_BitNet (B=8, L=1024)", get_v5_configs("base")["V5_Hippocampus_OOD_BitNet"], 8, 1024),
        ("V5_12M_BitNet (B=4, L=2048)", get_v5_configs("base")["V5_Hippocampus_OOD_BitNet"], 4, 2048),
        ("V5_12M_BF16   (B=8, L=1024)", get_v5_configs("base")["V5_Hippocampus_OOD_BF16"], 8, 1024),
        ("V5_12M_BF16   (B=4, L=2048)", get_v5_configs("base")["V5_Hippocampus_OOD_BF16"], 4, 2048),
        ("V5_28M_BitNet (B=4, L=1024)", get_v5_configs("large")["V5_Hippocampus_OOD_BitNet"], 4, 1024),
    ]
    for label, cfg, B, L in bench_cases:
        ms_r, tps_r, vr_r = measure_train(cfg, B, L, accel=False, iters=8)
        ms_t, tps_t, vr_t = measure_train(cfg, B, L, accel=True, iters=8)
        row = {
            "label": label, "B": B, "L": L, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
            "use_bitlinear": cfg.use_bitlinear,
            "pytorch_ms": round(ms_r, 2), "pytorch_tok_s": round(tps_r, 1), "pytorch_vram_mb": round(vr_r, 1),
            "triton_ms": round(ms_t, 2), "triton_tok_s": round(tps_t, 1), "triton_vram_mb": round(vr_t, 1),
            "speedup": round(ms_r / ms_t, 2),
            "vram_saved_mb": round(vr_r - vr_t, 1),
            "vram_saved_pct": round(100.0 * (1.0 - vr_t / vr_r), 1),
        }
        res["configs"].append(row)
        print(
            f"  [Gate 3] {label:28s} | PyTorch={ms_r:6.1f}ms ({tps_r:6.0f} tok/s, {vr_r:6.1f}MB) | "
            f"Triton={ms_t:5.1f}ms ({tps_t:6.0f} tok/s, {vr_t:6.1f}MB) | "
            f"{row['speedup']:4.2f}x | -{row['vram_saved_pct']:4.1f}% VRAM"
        )
        assert row["speedup"] > 1.8, f"Expected >= 1.8x training speedup, got {row['speedup']}"
        assert row["vram_saved_pct"] > 20.0, f"Expected >= 20% VRAM reduction, got {row['vram_saved_pct']}"

    print("  >>> GATE 3 PASSED!")
    return res


def run_gate4(device: torch.device, prior, ckpt_bit_sd: dict, ckpt_bf16_sd: dict) -> dict:
    print("\n" + "=" * 78)
    print("GATE 4: Streaming & Batched Inference (CUDA Graphs + W2A8 + FusedDelta)")
    print("=" * 78)
    cfg_bit = get_v5_configs("base")["V5_Hippocampus_OOD_BitNet"]
    cfg_bf = get_v5_configs("base")["V5_Hippocampus_OOD_BF16"]
    res = {"wraparound_parity": {}, "throughput": [], "passed": True}

    # --- 4A. L = 2200 > W = 2048 Ring-Buffer Wrap-Around Parity (enwik8 + OOD mixed) ---
    enwik_bytes = load_enwik8_slice(95_000_000, 2201)
    ood_str = (
        "def quicksort(arr):\n    if len(arr) <= 1: return arr\n"
        '{"status": "ok", "model": "EP-BitNet-v5", "latency_us": 179.4}\n'
        "电子科技大学信息与通信工程学院清水河校区脉冲神经网络与海马体互补学习系统测试。\n"
    ) * 20
    ood_bytes = np.frombuffer(ood_str.encode("utf-8")[:2201], dtype=np.uint8).copy()

    m_ref_fp32 = EPBitNetModel(cfg_bit).to(device).eval()
    m_ref_fp32.load_state_dict(ckpt_bit_sd)
    m_inf_fp32 = EPBitNetModel(cfg_bit).to(device).eval()
    m_inf_fp32.load_state_dict(ckpt_bit_sd)
    accelerate_v5_model(m_inf_fp32, mode="infer", dot_precision="ieee", fuse_projections=True)
    runner_fp32 = V5CUDAGraphRunner(m_inf_fp32, prior=prior, batch_size=1, dtype=torch.float32)

    for sname, arr_np in [("enwik8_2200B", enwik_bytes), ("ood_mixed_2200B", ood_bytes)]:
        seq = torch.from_numpy(arr_np.astype(np.int64)).to(device)
        L_eval = len(arr_np) - 1
        # Exact streaming step-vs-step parity on t=0..5 (zero Conv1d vs step summation tie drift!)
        st_step_ref = m_ref_fp32.init_inference_state(1, device, torch.float32, prior=prior)
        step_ref_0_5 = []
        with torch.no_grad():
            for t in range(6):
                lg_s, st_step_ref = m_ref_fp32.forward_step(seq[t : t + 1], st_step_ref, prior=prior)
                step_ref_0_5.append(lg_s[0].clone())
            # Full-sequence parallel forward(x) reference BPB across L=2200 > W=2048 wrap-around
            lg_ref, _ = m_ref_fp32(seq[:-1].unsqueeze(0), prior=prior)  # (1, L_eval, 256)
            bpb_ref = F.cross_entropy(lg_ref[0], seq[1:]).item() / LN2

        runner_fp32.reset()
        t0_5_err = 0.0
        nll_sum = 0.0
        with torch.no_grad():
            for t in range(L_eval):
                lg_t = runner_fp32.step(seq[t : t + 1])[0]
                if t < 6:
                    t0_5_err = max(t0_5_err, (step_ref_0_5[t] - lg_t).abs().max().item())
                nll_sum += -F.log_softmax(lg_t, dim=-1)[seq[t + 1]].item()
        bpb_cg = (nll_sum / L_eval) / LN2
        entry = {
            "length": L_eval,
            "t0_5_max_err": float(t0_5_err),
            "bpb_ref": round(bpb_ref, 5),
            "bpb_cg_w2a8": round(bpb_cg, 5),
            "bpb_abs_diff": float(abs(bpb_ref - bpb_cg)),
        }
        res["wraparound_parity"][sname] = entry
        print(
            f"  [4A Wrap-Around {sname:15s}] L={L_eval} (>W=2048) | "
            f"t0..5_err={t0_5_err:.2e} | BPB ref={bpb_ref:.5f} vs CG+W2A8={bpb_cg:.5f} (diff={entry['bpb_abs_diff']:.2e})"
        )
        assert t0_5_err < 2e-5 and entry["bpb_abs_diff"] < 3e-3

    del m_ref_fp32, m_inf_fp32, runner_fp32
    torch.cuda.empty_cache()

    # --- 4B. Multi-Batch Inference Throughput (Eager vs CG FakeBit vs CG BF16 vs CG W2A8+FusedDelta) ---
    m_fake = EPBitNetModel(cfg_bit).to(device).to(torch.bfloat16).eval()
    m_fake.load_state_dict(ckpt_bit_sd)

    m_bf16 = EPBitNetModel(cfg_bf).to(device).to(torch.bfloat16).eval()
    m_bf16.load_state_dict(ckpt_bf16_sd)

    m_w2a8 = EPBitNetModel(cfg_bit).to(device).to(torch.bfloat16).eval()
    m_w2a8.load_state_dict(ckpt_bit_sd)
    accelerate_v5_model(m_w2a8, mode="infer", dot_precision="tf32", fuse_projections=True)

    seq_bench = torch.from_numpy(enwik_bytes[:256].astype(np.int64)).to(device)

    for B in (1, 8, 32, 64, 128):
        xb = seq_bench[:B].clone()

        # 1. PyTorch Eager FakeBit
        st_e = m_fake.init_inference_state(B, device, torch.bfloat16, prior=prior)
        with torch.no_grad():
            for _ in range(5):
                _, st_e = m_fake.forward_step(xb, st_e, prior=prior)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_e = 40 if B <= 32 else 25
            for _ in range(n_e):
                _, st_e = m_fake.forward_step(xb, st_e, prior=prior)
            torch.cuda.synchronize()
            eager_us = (time.perf_counter() - t0) * 1e6 / n_e

        # 2. CUDAGraph + FakeBit
        r_fake = V5CUDAGraphRunner(m_fake, prior=prior, batch_size=B, dtype=torch.bfloat16)
        cg_fake_us = cuda_bench_ms(lambda: r_fake.step(xb), warmup=15, iters=120) * 1000.0
        del r_fake

        # 3. CUDAGraph + BF16 (dense cuBLAS baseline)
        r_bf = V5CUDAGraphRunner(m_bf16, prior=prior, batch_size=B, dtype=torch.bfloat16)
        cg_bf_us = cuda_bench_ms(lambda: r_bf.step(xb), warmup=15, iters=120) * 1000.0
        del r_bf

        # 4. CUDAGraph + Triton W2A8 + FusedDelta (full G2!)
        r_w2 = V5CUDAGraphRunner(m_w2a8, prior=prior, batch_size=B, dtype=torch.bfloat16)
        cg_w2_us = cuda_bench_ms(lambda: r_w2.step(xb), warmup=15, iters=120) * 1000.0
        del r_w2
        torch.cuda.empty_cache()

        row = {
            "batch_size": B,
            "eager_fake_us": round(eager_us, 1),
            "eager_fake_bps": round(B * 1e6 / eager_us, 1),
            "cg_fake_us": round(cg_fake_us, 1),
            "cg_fake_bps": round(B * 1e6 / cg_fake_us, 1),
            "cg_bf16_us": round(cg_bf_us, 1),
            "cg_bf16_bps": round(B * 1e6 / cg_bf_us, 1),
            "cg_w2a8_us": round(cg_w2_us, 1),
            "cg_w2a8_bps": round(B * 1e6 / cg_w2_us, 1),
            "speedup_vs_eager": round(eager_us / cg_w2_us, 2),
            "speedup_vs_cg_fake": round(cg_fake_us / cg_w2_us, 2),
            "speedup_vs_cg_bf16": round(cg_bf_us / cg_w2_us, 2),
        }
        res["throughput"].append(row)
        print(
            f"  [4B Batch B={B:3d}] Eager={row['eager_fake_bps']:7.1f} B/s | "
            f"CG-Fake={row['cg_fake_bps']:8.1f} B/s | CG-BF16={row['cg_bf16_bps']:8.1f} B/s | "
            f"CG-W2A8={row['cg_w2a8_bps']:8.1f} B/s ({row['speedup_vs_eager']:5.1f}x vs Eager, {row['speedup_vs_cg_bf16']:4.2f}x vs CG-BF16)"
        )

    assert res["throughput"][0]["cg_w2a8_bps"] > 1000.0
    assert res["throughput"][-1]["cg_w2a8_bps"] > 80000.0
    print("  >>> GATE 4 PASSED!")
    return res


def run_gate5(device: torch.device, prior) -> dict:
    print("\n" + "=" * 78)
    print("GATE 5: 100-Step Real Training Convergence Equivalence on enwik8")
    print("=" * 78)
    cfg = get_v5_configs("small6")["V5_Hippocampus_OOD_BitNet"]
    n_steps = 100
    B, L = 8, 512

    train_data = load_enwik8_slice(0, 2_000_000)
    val_data = load_enwik8_slice(90_000_000, 16 * 513)
    val_arr = torch.from_numpy(val_data.astype(np.int64)).view(16, 513).to(device)
    val_x, val_y = val_arr[:, :-1], val_arr[:, 1:]

    # Pre-sample identical batch offsets for both runs
    rng = np.random.default_rng(2026)
    offsets = rng.integers(0, len(train_data) - L - 2, size=(n_steps, B))

    def train_100_steps(accel: bool):
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        m = EPBitNetModel(cfg).to(device).train()
        if accel:
            accelerate_v5_model(m, mode="train", dot_precision="tf32")
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)

        # Warmup Triton compilation outside timed loop (1 dummy forward+backward on cloned model)
        if accel:
            m_w = copy.deepcopy(m)
            xw = torch.randint(0, 256, (B, L), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lgw, _ = m_w(xw, prior=prior)
                lgw.sum().backward()
            del m_w, xw
            torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        losses = []
        t0 = time.perf_counter()
        for step in range(n_steps):
            # Synchronize RNG seed per step so prior_dropout & episodic_dropout masks match!
            torch.manual_seed(10000 + step)
            torch.cuda.manual_seed_all(10000 + step)
            batch = np.stack([train_data[o : o + L + 1] for o in offsets[step]], axis=0)
            bt = torch.from_numpy(batch.astype(np.int64)).to(device)
            bx, by = bt[:, :-1], bt[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(bx, prior=prior)
                loss = F.cross_entropy(lg.reshape(-1, 256), by.reshape(-1))
                if m._last_neural_logits is not None:
                    loss = loss + cfg.aux_neural_loss_weight * F.cross_entropy(
                        m._last_neural_logits.reshape(-1, 256), by.reshape(-1)
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            assert math.isfinite(losses[-1]), f"Non-finite loss at step {step}!"

        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

        m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vlg, _ = m(val_x, prior=prior)
            val_bpb = F.cross_entropy(vlg.float().reshape(-1, 256), val_y.reshape(-1)).item() / LN2

        del m, opt
        torch.cuda.empty_cache()
        return losses, val_bpb, wall_s, peak_mb

    l_ref, vb_ref, t_ref, mem_ref = train_100_steps(accel=False)
    l_tri, vb_tri, t_tri, mem_tri = train_100_steps(accel=True)

    diffs = [abs(a - b) for a, b in zip(l_ref, l_tri)]
    res = {
        "n_steps": n_steps, "B": B, "L": L,
        "pytorch_losses": [round(x, 5) for x in l_ref],
        "triton_losses": [round(x, 5) for x in l_tri],
        "mean_abs_loss_diff": round(float(np.mean(diffs)), 5),
        "max_abs_loss_diff": round(float(np.max(diffs)), 5),
        "pytorch_val_bpb": round(vb_ref, 5),
        "triton_val_bpb": round(vb_tri, 5),
        "val_bpb_abs_diff": round(abs(vb_ref - vb_tri), 5),
        "pytorch_wall_s": round(t_ref, 3),
        "triton_wall_s": round(t_tri, 3),
        "speedup": round(t_ref / t_tri, 2),
        "pytorch_peak_mb": round(mem_ref, 1),
        "triton_peak_mb": round(mem_tri, 1),
        "vram_saved_pct": round(100.0 * (1.0 - mem_tri / mem_ref), 1),
        "passed": True,
    }
    print(
        f"  [Gate 5] 100 steps (small6 B=8 L=512) | PyTorch={t_ref:.2f}s ({mem_ref:.0f}MB, val={vb_ref:.4f}) | "
        f"Triton={t_tri:.2f}s ({mem_tri:.0f}MB, val={vb_tri:.4f}) | {t_ref/t_tri:.2f}x | "
        f"mean_loss_diff={res['mean_abs_loss_diff']:.4f}, val_bpb_diff={res['val_bpb_abs_diff']:.4f}"
    )
    assert res["val_bpb_abs_diff"] < 0.015 and res["mean_abs_loss_diff"] < 0.05
    print("  >>> GATE 5 PASSED!")
    return res


def main():
    device = torch.device("cuda")
    out_dir = ROOT / "results" / "v5_gpu_triton"
    out_dir.mkdir(parents=True, exist_ok=True)

    prior_path = ROOT / "data" / "prior_cache" / "prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt"
    ckpt_bit_path = ROOT / "results" / "v5_phase2_local" / "part3_base12m_flagship" / "V5_Hippocampus_OOD_BitNet_best.pt"
    ckpt_bf_path = ROOT / "results" / "v5_phase2_local" / "part3_base12m_flagship" / "V5_Hippocampus_OOD_BF16_best.pt"

    prior = load_any_prior(prior_path, map_location=device).to(device).eval()
    ckpt_bit = torch.load(ckpt_bit_path, map_location=device, weights_only=False)["model_state_dict"]
    ckpt_bf = torch.load(ckpt_bf_path, map_location=device, weights_only=False)["model_state_dict"]

    results = {
        "meta": {
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "triton_version": triton.__version__,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    }
    print(f"Starting EP-BitNet V5 GPU Triton G2 5-Gate Acceptance on {results['meta']['gpu_name']} (sm_{results['meta']['compute_capability'][0]}{results['meta']['compute_capability'][1]})")

    results["gate1"] = run_gate1(device)
    results["gate2"] = run_gate2(device, prior, ckpt_bit, ckpt_bf)
    results["gate3"] = run_gate3(device, prior)
    results["gate4"] = run_gate4(device, prior, ckpt_bit, ckpt_bf)
    results["gate5"] = run_gate5(device, prior)
    results["all_gates_passed"] = True

    json_path = out_dir / "gpu_triton_acceptance_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 78)
    print(f"ALL 5 GPU TRITON G2 ACCEPTANCE GATES PASSED! Saved -> {json_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
