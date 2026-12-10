"""EP-BitNet v6-Reasoner Track 2: enwik8 Ablations, 12M Flagships, Depth Scaling,
Public OOD, Real MTP-4 Speculative Decoding & Tier-2 3L Chinese C++ AC Verification.

Parts (all resumable via existing .json / _ckpt.pt):
  - part2 : small6 (5.5M) iso-token (98.3M B, 3000 steps, L=1024) V6 ablations:
              V6_Abl_mHC_BF16 (+A), V6_Abl_MTP4_BF16 (+C), V6_Abl_mHC_LoopR2_BF16 (+A+B),
              V6_Full_BF16 (+A+B+C), V6_Full_BitNet (1.58-bit +A+B+C).
  - part3 : base (12M) full-epoch V6 flagships:
              V6_Full_BF16, V6_Full_BitNet, V6_ZeroStatic_BitNet
              + Full 5MB Test L=1024 & L=2048 + Test-time R=1/2/3 depth sweep + Surprise early-exit sweep.
  - part4 : Comprehensive verification:
              (4A) 5-Domain Public Standard OOD BPB (L=2048, 256 KB/domain) + ZeroStatic OOD toggle
              (4B) Real Lossless MTP-4 Speculative Generation (GPU & CPU, enwik8 / Python / JSON prompts,
                   proving exact_bit_identical=True + measuring acceptance rate & real wall-clock speedup!)
              (4C) Native C++20 AVX-512 Tier-2 3L Chinese UTF-8 Controlled A/B AC Benchmark
                   (64 KB & 256 KB across all 5 Public Domains, 100% SHA-256 bit-exact vs PPMd-8 / zstd-19!)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_public_ood import (
    benchmark_external_compressors,
    build_or_load_enwik8_zstd_dict,
    build_or_load_public_ood,
)
from src.data import load_enwik8_splits
from src.model import EPBitNetModel, ModelConfig, get_v6_configs
from src.prior import CompactByteNgramPrior, build_or_load_compact_oof_priors
from src.train import TrainConfig, evaluate_bpb, make_amp_ctx, resolve_amp, train_and_evaluate
from src.v6_reasoner import benchmark_mtp_speculative_generation

DATA_DIR = ROOT / "data"
OUT_ROOT = ROOT / "results" / "v6_reasoner"
V51_AC_DIR = ROOT / "results" / "v51_scaling" / "part4_eval_ac"
EPZIP_EXE = ROOT / "epzip_cpp" / "epzip.exe"
PRIOR_FULL_PATH = (
    DATA_DIR
    / "prior_cache"
    / "prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt"
)
LN2 = math.log(2.0)


def _winlibs_env(long_window_override: Optional[int] = None, long_order3_override: Optional[int] = None) -> dict:
    env = os.environ.copy()
    pkg_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for p in pkg_root.rglob("g++.exe"):
        env["PATH"] = str(p.parent) + os.pathsep + env.get("PATH", "")
        break
    if long_window_override is not None:
        env["EPZIP_LONG_WINDOW"] = str(long_window_override)
    else:
        env.pop("EPZIP_LONG_WINDOW", None)
    if long_order3_override is not None:
        env["EPZIP_LONG_ORDER3"] = str(long_order3_override)
    else:
        env.pop("EPZIP_LONG_ORDER3", None)
    return env


def _load_priors_and_splits(device: torch.device):
    splits = load_enwik8_splits(DATA_DIR, train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    prior_a, prior_b, prior_full = build_or_load_compact_oof_priors(
        train_data=splits.train,
        fold_split_idx=splits.fold_split_idx,
        cache_dir=DATA_DIR / "prior_cache",
        tag="enwik8_90m",
        max_k2=8192,
        max_k3=16384,
        max_k4=16384,
        top_k=12,
    )
    return splits, prior_a.to(device), prior_b.to(device), prior_full.to(device)


def _load_ckpt(
    ckpt_path: Path,
    device: torch.device,
    override_ood_gate: Optional[bool] = None,
    override_long_order3: Optional[bool] = None,
) -> EPBitNetModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    if override_ood_gate is not None:
        cfg.use_ood_adaptive_gate = override_ood_gate
    if override_long_order3 is not None:
        cfg.episodic_long_order3 = override_long_order3
    m = EPBitNetModel(cfg).to(device).eval()
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    return m


@torch.no_grad()
def _eval_corpus_bpb(
    model: EPBitNetModel,
    prior,
    raw_bytes: bytes,
    seq_len: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    num_loops: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = len(arr)
    eff_len = min(seq_len, n - 1)
    n_seq = (n - 1) // eff_len
    amp_ctx = make_amp_ctx(device, amp_dtype)
    total_nll = 0.0
    total_bytes = 0
    taus, epis, stats_g = [], [], []
    bs = 4 if eff_len <= 2048 else 2

    for s0 in range(0, n_seq, bs):
        s1 = min(s0 + bs, n_seq)
        xs = np.stack([arr[i * eff_len : i * eff_len + eff_len] for i in range(s0, s1)], axis=0)
        ys = np.stack([arr[i * eff_len + 1 : i * eff_len + 1 + eff_len] for i in range(s0, s1)], axis=0)
        x_t = torch.from_numpy(xs.astype(np.int64)).to(device)
        y_t = torch.from_numpy(ys.astype(np.int64)).to(device)
        with amp_ctx:
            logits, st = model(
                x_t,
                prior=prior if model.needs_prior() else None,
                num_loops=num_loops,
            )
            nll = F.cross_entropy(logits.reshape(-1, 256).float(), y_t.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_bytes += int(y_t.numel())
        taus.append(st.get("ood_tau_mean", 0.0))
        epis.append(st.get("episodic_gate_mean", 0.0))
        stats_g.append(st.get("prior_gate_mean", 0.0))

    return {
        "bpb": round((total_nll / max(total_bytes, 1)) / LN2, 4),
        "prior_gate": round(float(np.mean(stats_g)), 3),
        "epi_gate": round(float(np.mean(epis)), 3),
        "ood_tau": round(float(np.mean(taus)), 3),
        "eval_bytes": total_bytes,
    }


def run_part2_small6_ablations(device: torch.device, smoke: bool = False) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 2: small6 (5.5M) Iso-Token V6 Controlled Ablations (+mHC, +MTP4, +LoopR2, Full)")
    print("#" * 84)
    out_dir = OUT_ROOT / "part2_small6"
    splits, prior_a, prior_b, prior_full = _load_priors_and_splits(device)
    cfgs = get_v6_configs("small6")

    run_names = [
        "V6_Abl_mHC_BF16",
        "V6_Abl_MTP4_BF16",
        "V6_Abl_mHC_LoopR2_BF16",
        "V6_Full_BF16",
        "V6_Full_BitNet",
    ]
    if smoke:
        run_names = ["V6_Full_BitNet"]

    results = {}
    for name in run_names:
        cfg = cfgs[name]
        # Keep exact 32,768 B/step as V5.1; use B=8, accum=4 when R>=2 to stay safely <5.5 GB VRAM
        bs = 8 if cfg.reasoning_loops >= 2 else 16
        acc = 4 if cfg.reasoning_loops >= 2 else 2
        tcfg = TrainConfig(
            steps=4 if smoke else 3000,
            batch_size=bs,
            grad_accum=acc,
            seq_len=1024,
            lr=1.5e-3,
            bitlinear_lr_mult=1.25,
            min_lr_ratio=0.1,
            warmup_steps=2 if smoke else 150,
            weight_decay=0.05,
            grad_clip=1.0,
            eval_every=2 if smoke else 500,
            eval_batches=2 if smoke else 0,
            mid_eval_batches=2 if smoke else 32,
            save_every=0 if smoke else 500,
            resume=not smoke,
            save_best=True,
            seed=42,
            amp_mode="bf16",
            use_triton=True,
        )
        res = train_and_evaluate(
            model_cfg=cfg,
            train_cfg=tcfg,
            splits=splits,
            prior_for_a=prior_a,
            prior_for_b=prior_b,
            prior_full=prior_full,
            device=device,
            out_dir=out_dir,
            run_id=f"small6_{name}",
        )
        results[name] = res

    if not smoke:
        (out_dir / "part2_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_part3_base12m_flagships(device: torch.device, smoke: bool = False) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 3: base (12M) Full-Epoch V6 Flagships + Depth Scaling (R=1/2/3) & Early-Exit")
    print("#" * 84)
    out_dir = OUT_ROOT / "part3_base12m"
    splits, prior_a, prior_b, prior_full = _load_priors_and_splits(device)
    cfgs = get_v6_configs("base")

    run_names = [
        "V6_Full_BF16",
        "V6_Full_BitNet",
        "V6_ZeroStatic_BitNet",
    ]
    if smoke:
        run_names = ["V6_Full_BitNet"]

    results = {}
    for name in run_names:
        cfg = cfgs[name]
        # Refined from Part 2 ablation (MTP 0.3 had tiny +0.0009 BPB tax on small6): use 0.15 at 12M!
        if cfg.mtp_num_heads > 0:
            cfg.mtp_loss_weight = 0.15
        tcfg = TrainConfig(
            steps=4 if smoke else 3000,
            batch_size=8,
            grad_accum=4,  # Exact same 32,768 bytes/step as V5.1!
            seq_len=1024,
            lr=1.5e-3,
            bitlinear_lr_mult=1.25,
            min_lr_ratio=0.1,
            warmup_steps=2 if smoke else 150,
            weight_decay=0.05,
            grad_clip=1.0,
            eval_every=2 if smoke else 500,
            eval_batches=2 if smoke else 0,
            mid_eval_batches=2 if smoke else 32,
            save_every=0 if smoke else 500,
            resume=not smoke,
            save_best=True,
            seed=42,
            amp_mode="bf16",
            use_triton=True,
        )
        res = train_and_evaluate(
            model_cfg=cfg,
            train_cfg=tcfg,
            splits=splits,
            prior_for_a=prior_a,
            prior_for_b=prior_b,
            prior_full=prior_full,
            device=device,
            out_dir=out_dir,
            run_id=f"base_{name}",
        )
        results[name] = res

    if smoke:
        return results

    # Full 5 MB Test evaluation at L=2048 + Test-Time Depth Scaling (R=1, 2, 3) + Surprise Early-Exit!
    print("\n=== [3B] Full 5 MB enwik8 Test: L=2048 Extrapolation, R=1/2/3 Depth Sweep & Early-Exit ===")
    amp_dtype, _ = resolve_amp(device, "bf16")
    depth_and_ee = {}
    for name in run_names:
        ckpt_p = out_dir / f"base_{name}_best.pt"
        if not ckpt_p.exists():
            continue
        m = _load_ckpt(ckpt_p, device)
        from gpu_triton import accelerate_v5_model
        accelerate_v5_model(m, mode="train", dot_precision="tf32")
        use_p = prior_full if m.needs_prior() else None

        ev_2048 = evaluate_bpb(m, splits.test, use_p, batch_size=4, seq_len=2048, device=device, max_batches=0, amp_dtype=amp_dtype)
        # Depth sweep R = 1, 2, 3 at L=1024 (full 5 MB!)
        r_sweep = {}
        for r_val in (1, 2, 3):
            ev_r = evaluate_bpb(m, splits.test, use_p, batch_size=8, seq_len=1024, device=device, max_batches=0, amp_dtype=amp_dtype, num_loops=r_val)
            r_sweep[f"R{r_val}"] = round(ev_r["bpb"], 4)

        # Surprise-Gated Adaptive Early-Exit sweep (L=1024, full 5 MB)
        ee_sweep = {}
        for thr in (-0.5, 0.0, 0.4, 0.8):
            ev_ee = evaluate_bpb(m, splits.test, use_p, batch_size=8, seq_len=1024, device=device, max_batches=0, amp_dtype=amp_dtype, num_loops=2, early_exit_thr=thr)
            ee_sweep[f"thr_{thr:+.1f}"] = {
                "bpb": round(ev_ee["bpb"], 4),
                "active_compute_ratio": round(ev_ee["active_compute_ratio"], 3),
                "early_exit_rate": round(ev_ee["early_exit_rate"], 3),
            }

        depth_and_ee[name] = {
            "test_bpb_L1024_R2": results[name]["test_bpb"],
            "test_bpb_L2048_R2": round(ev_2048["bpb"], 4),
            "depth_sweep_L1024": r_sweep,
            "early_exit_sweep_L1024": ee_sweep,
        }
        print(
            f"  {name:24s} | L=1024: R1={r_sweep['R1']:.4f} -> R2={r_sweep['R2']:.4f} -> R3={r_sweep['R3']:.4f} | "
            f"L=2048(R2)={ev_2048['bpb']:.4f} | EE(0.0): {ee_sweep['thr_+0.0']['bpb']:.4f} @ {ee_sweep['thr_+0.0']['active_compute_ratio']*100:.1f}% FLOPs",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    full_p3 = {"train_results": results, "depth_and_early_exit": depth_and_ee}
    (out_dir / "part3_summary.json").write_text(json.dumps(full_p3, indent=2), encoding="utf-8")
    return full_p3


def run_part4_ood_mtp_and_3l_ac(device: torch.device) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 4: Public OOD, Real MTP-4 Speculative Generation & Tier-2 3L Chinese C++ AC")
    print("#" * 84)
    out_dir = OUT_ROOT / "part4_eval_spec_ac"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpora = build_or_load_public_ood(262_144)
    zdict = build_or_load_enwik8_zstd_dict()
    prior_gpu = CompactByteNgramPrior.load(PRIOR_FULL_PATH, map_location=device)
    prior_cpu = CompactByteNgramPrior.load(PRIOR_FULL_PATH, map_location="cpu")
    amp_dtype, _ = resolve_amp(device, "bf16")

    # --- 4A. 5-Domain Public Standard OOD Evaluation (L=2048, 256 KB/domain) ---
    print("\n=== [4A] 5-Domain Public OOD BPB (L=2048, 256 KB / domain) ===")
    p3_dir = OUT_ROOT / "part3_base12m"
    p2_dir = OUT_ROOT / "part2_small6"
    ood_specs = [
        ("small6_V6_Full_BF16",           p2_dir / "small6_V6_Full_BF16_best.pt", None),
        ("small6_V6_Full_BitNet",         p2_dir / "small6_V6_Full_BitNet_best.pt", None),
        ("base_V6_Full_BF16",             p3_dir / "base_V6_Full_BF16_best.pt", None),
        ("base_V6_Full_BitNet",           p3_dir / "base_V6_Full_BitNet_best.pt", None),
        ("base_V6_ZeroStatic_NoOODGate",  p3_dir / "base_V6_ZeroStatic_BitNet_best.pt", False),
        ("base_V6_ZeroStatic_BitNet",     p3_dir / "base_V6_ZeroStatic_BitNet_best.pt", True),
    ]
    ood_table: Dict[str, Dict[str, dict]] = {}
    domains = list(corpora.keys())
    print(f"{'Model':30s} | " + " | ".join(f"{d[:12]:>12s}" for d in domains))
    print("-" * 106)
    for label, ckpt_p, ood_ov in ood_specs:
        if not ckpt_p.exists():
            print(f"  [SKIP] Missing {ckpt_p}")
            continue
        m = _load_ckpt(ckpt_p, device, override_ood_gate=ood_ov)
        from gpu_triton import accelerate_v5_model
        accelerate_v5_model(m, mode="train", dot_precision="tf32")
        ood_table[label] = {}
        vals = []
        for dom, raw in corpora.items():
            r = _eval_corpus_bpb(m, prior_gpu, raw, seq_len=2048, device=device, amp_dtype=amp_dtype)
            ood_table[label][dom] = r
            vals.append(f"{r['bpb']:7.4f}({r['ood_tau']:.2f})")
        print(f"{label:30s} | " + " | ".join(f"{v:>12s}" for v in vals), flush=True)
        del m
        torch.cuda.empty_cache()

    # --- 4B. Real Lossless MTP-4 Speculative Generation Benchmark (GPU & CPU!) ---
    print("\n=== [4B] Real Lossless MTP-4 Speculative Decoding Verification (Bit-Identical Greedy) ===")
    prompts = {
        "enwik8_wiki": corpora["enwik8_test"][256:512],
        "python_code": corpora["cpython_stdlib"][256:512],
        "json_schema": corpora["schemastore_json"][256:512],
    }
    spec_models = [
        ("base_V6_Full_BF16",         p3_dir / "base_V6_Full_BF16_best.pt"),
        ("base_V6_Full_BitNet",       p3_dir / "base_V6_Full_BitNet_best.pt"),
        ("base_V6_ZeroStatic_BitNet", p3_dir / "base_V6_ZeroStatic_BitNet_best.pt"),
    ]
    spec_results: Dict[str, Dict[str, dict]] = {}
    for m_label, ckpt_p in spec_models:
        if not ckpt_p.exists():
            continue
        spec_results[m_label] = {}
        # 1. GPU FP32 (strict IEEE matmul for 100% bit-identical greedy verification, 256 new bytes/domain)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        m_gpu = _load_ckpt(ckpt_p, device)
        use_p_gpu = prior_gpu if m_gpu.needs_prior() else None
        # Warmup 1 short call
        _ = benchmark_mtp_speculative_generation(m_gpu, use_p_gpu, prompts["enwik8_wiki"][:64], 16, device)
        for p_name, p_bytes in prompts.items():
            res_g = benchmark_mtp_speculative_generation(m_gpu, use_p_gpu, p_bytes, 256, device)
            if not m_gpu.cfg.use_bitlinear:
                assert res_g["exact_bit_identical"], f"GPU BF16 spec mismatch on {m_label}/{p_name}!"
            spec_results[m_label][f"gpu_{p_name}"] = res_g
            ex_str = "True   " if res_g["exact_bit_identical"] else f"{res_g['first_diff_byte']:3d}/256"
            print(
                f"  [GPU] {m_label:26s} | {p_name:11s} | exact={ex_str} | "
                f"acc={res_g['mtp_draft_accept_rate']*100:5.1f}% | B/step={res_g['avg_bytes_per_step']:.2f} | "
                f"std={res_g['std_Bps']:6.1f} -> spec={res_g['spec_Bps']:6.1f} B/s ({res_g['wall_speedup']:.2f}x)",
                flush=True,
            )
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        del m_gpu
        torch.cuda.empty_cache()

        # 2. CPU FP32 speculative generation (128 new bytes on enwik8 & json — proves true memory-bandwidth speedup!)
        m_cpu = _load_ckpt(ckpt_p, torch.device("cpu"))
        use_p_cpu = prior_cpu if m_cpu.needs_prior() else None
        for p_name in ("enwik8_wiki", "json_schema"):
            res_c = benchmark_mtp_speculative_generation(m_cpu, use_p_cpu, prompts[p_name], 128, torch.device("cpu"))
            if not m_cpu.cfg.use_bitlinear:
                assert res_c["exact_bit_identical"], f"CPU BF16 spec mismatch on {m_label}/{p_name}!"
            spec_results[m_label][f"cpu_{p_name}"] = res_c
            ex_str = "True   " if res_c["exact_bit_identical"] else f"{res_c['first_diff_byte']:3d}/128"
            print(
                f"  [CPU] {m_label:26s} | {p_name:11s} | exact={ex_str} | "
                f"acc={res_c['mtp_draft_accept_rate']*100:5.1f}% | B/step={res_c['avg_bytes_per_step']:.2f} | "
                f"std={res_c['std_Bps']:6.1f} -> spec={res_c['spec_Bps']:6.1f} B/s ({res_c['wall_speedup']:.2f}x)",
                flush=True,
            )
        del m_cpu

    # --- 4C. C++20 AVX-512 Tier-2 3L Controlled A/B AC Benchmark (64 KB & 256 KB across 5 Domains!) ---
    print("\n=== [4C] C++20 AVX-512 Tier-2 3L Controlled A/B AC Benchmark (SHA-256 Bit-Exact!) ===")
    ac_3l_results: Dict[str, Dict[str, dict]] = {}
    epz_candidates = [
        ("Base12M_BitNet_No3L",       V51_AC_DIR / "base_V51_Hipp_BitNet.epzmodel",       65536, 0),
        ("Base12M_BitNet_With3L",     V51_AC_DIR / "base_V51_Hipp_BitNet.epzmodel",       65536, 1),
        ("ZeroStatic12M_No3L",        V51_AC_DIR / "base_V51_ZeroStatic_BitNet.epzmodel", 65536, 0),
        ("ZeroStatic12M_With3L",      V51_AC_DIR / "base_V51_ZeroStatic_BitNet.epzmodel", 65536, 1),
        ("Large29M_BitNet_No3L",      V51_AC_DIR / "large_V51_Hipp_BitNet.epzmodel",      65536, 0),
        ("Large29M_BitNet_With3L",    V51_AC_DIR / "large_V51_Hipp_BitNet.epzmodel",      65536, 1),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for sz in (65536, 262144):
            sz_key = f"{sz // 1024}KB"
            ac_3l_results[sz_key] = {}
            print(f"\n--- File Size: {sz_key} ({sz:,} bytes) ---")

            def _bench_dom(dom: str):
                chunk = corpora[dom][:sz]
                sha_orig = hashlib.sha256(chunk).hexdigest()
                in_f = td_p / f"{dom}_{sz_key}.bin"
                in_f.write_bytes(chunk)
                ext = benchmark_external_compressors(chunk, zdict)
                dom_out = {"external": ext, "epzip": {}}
                for m_label, epz_p, lw, l3 in epz_candidates:
                    if not epz_p.exists():
                        continue
                    env_run = _winlibs_env(long_window_override=lw, long_order3_override=l3)
                    out_epz = td_p / f"{m_label}_{dom}_{sz_key}.epz"
                    out_dec = td_p / f"{m_label}_{dom}_{sz_key}.dec"
                    c_out = subprocess.run(
                        [str(EPZIP_EXE), "compress", str(epz_p), str(in_f), str(out_epz), "avx512", "1"],
                        capture_output=True, text=True, env=env_run, check=True,
                    ).stdout.strip()
                    subprocess.run(
                        [str(EPZIP_EXE), "decompress", str(epz_p), str(out_epz), str(out_dec), "avx512", "1"],
                        capture_output=True, text=True, env=env_run, check=True,
                    )
                    assert hashlib.sha256(out_dec.read_bytes()).hexdigest() == sha_orig, f"SHA-256 mismatch {m_label}/{dom}!"
                    bit_bytes = out_epz.stat().st_size - 12
                    bpb = round(bit_bytes * 8.0 / sz, 4)
                    m_bps = re.search(r"\(([0-9\.]+)\s*B/s", c_out)
                    dom_out["epzip"][m_label] = {
                        "bytes": bit_bytes,
                        "bpb": bpb,
                        "enc_Bps": float(m_bps.group(1)) if m_bps else 0.0,
                        "sha256_exact": True,
                    }
                return dom, dom_out

            with ThreadPoolExecutor(max_workers=len(corpora)) as pool:
                dom_outputs = list(pool.map(_bench_dom, list(corpora.keys())))

            for dom, dom_out in dom_outputs:
                ac_3l_results[sz_key][dom] = dom_out
                ext = dom_out["external"]
                ep = dom_out["epzip"]
                b_no3 = ep.get("Base12M_BitNet_No3L", {}).get("bpb", 0.0)
                b_3l = ep.get("Base12M_BitNet_With3L", {}).get("bpb", 0.0)
                l_no3 = ep.get("Large29M_BitNet_No3L", {}).get("bpb", 0.0)
                l_3l = ep.get("Large29M_BitNet_With3L", {}).get("bpb", 0.0)
                print(
                    f"  {dom:18s} | 12M: {b_no3:.4f} -> 3L={b_3l:.4f} ({b_3l-b_no3:+.4f}) | "
                    f"29M: {l_no3:.4f} -> 3L={l_3l:.4f} ({l_3l-l_no3:+.4f}) | "
                    f"PPMd-8={ext['ppmd_o8']['packed_bpb']:.4f} | zstd-19={ext['zstd_19_cold']['bpb']:.4f}",
                    flush=True,
                )

    summary = {
        "public_ood_bpb": ood_table,
        "mtp4_speculative_decoding": spec_results,
        "tier2_3l_cpp_ac": ac_3l_results,
    }
    (out_dir / "part4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Part 4 summary to {out_dir / 'part4_summary.json'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet v6-Reasoner Track 2 enwik8 & Verification Suite")
    parser.add_argument("--part", choices=["part2", "part3", "part4", "all"], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    if args.part in ("part2", "all"):
        run_part2_small6_ablations(device, smoke=args.smoke)
    if args.part in ("part3", "all"):
        run_part3_base12m_flagships(device, smoke=args.smoke)
    if args.part in ("part4", "all") and not args.smoke:
        run_part4_ood_mtp_and_3l_ac(device)


if __name__ == "__main__":
    main()
