"""EP-BitNet v5.1 Scaling, Ablation, Public OOD, Dual-Scale 64KB & C++ AVX-512 Benchmark Suite.

Orchestrates Plan A end-to-end with automatic checkpoint resume (`--resume`):
  - part1 : small6 (5.5M) 1.02-epoch controlled ablations (h_epi Legacy vs Fixed, Short vs Dual-Scale,
            BitNet Scaling Point #1) + external architecture baselines (Gated DeltaNet, RoPE Transformer).
  - part2 : base (12M) 1.09-epoch flagships (BF16, 4.39 MB BitNet, 2.98 MB ZeroStatic Neural-OOD BitNet)
            + external baselines (12M Gated DeltaNet, 12M RoPE Transformer).
  - part3 : large (28.5M) 1.09-epoch Scaling Point #3 (BF16, 7.94 MB BitNet, 28.5M Gated DeltaNet).
  - part4 : Comprehensive evaluation & verification:
              (4A) L=2048 5-Domain Public Standard OOD BPB + ZeroStatic OODGate=False vs True toggle
              (4B) Export small6 / base 12M / ZeroStatic 12M / large 28.5M BitNet to real 2-bit EPZ2 `.epzmodel`
              (4C) Native C++20 AVX-512 parity, kernel microbench, 1-core & 16-stream speed
              (4D) Multi-Scale (1 KB, 8 KB, 64 KB, 256 KB) SHA-256 bit-exact AC across 5 Public Domains:
                   Short-Only (W=2048) vs Dual-Scale (W=2048 + W_long=65536) vs PPMd-8 / PPMd-16 / zstd-19 / zstd+dict / lzma / bzip2 / gzip!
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
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from build_public_ood import (
    benchmark_external_compressors,
    build_or_load_enwik8_zstd_dict,
    build_or_load_public_ood,
)
from epzip_cpp.export_epzip import export_model
from src.bitlinear import model_size_report
from src.data import load_enwik8_splits
from src.model import EPBitNetModel, ModelConfig, get_v51_configs
from src.prior import CompactByteNgramPrior, build_or_load_compact_oof_priors
from src.train import TrainConfig, evaluate_bpb, make_amp_ctx, resolve_amp, train_and_evaluate

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_ROOT = ROOT / "results" / "v51_scaling"
EPZIP_EXE = ROOT / "epzip_cpp" / "epzip.exe"
PRIOR_FULL_PATH = (
    DATA_DIR
    / "prior_cache"
    / "prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt"
)
LN2 = math.log(2.0)


def _winlibs_env(long_window_override: Optional[int] = None) -> dict:
    env = os.environ.copy()
    pkg_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for p in pkg_root.rglob("g++.exe"):
        env["PATH"] = str(p.parent) + os.pathsep + env.get("PATH", "")
        break
    if long_window_override is not None:
        env["EPZIP_LONG_WINDOW"] = str(long_window_override)
    else:
        env.pop("EPZIP_LONG_WINDOW", None)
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


def run_part1_small6(device: torch.device, smoke: bool = False) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 1: small6 (5.5M) Full-Epoch Controlled Ablations & External Baselines")
    print("#" * 84)
    out_dir = OUT_ROOT / "part1_small6"
    splits, prior_a, prior_b, prior_full = _load_priors_and_splits(device)
    cfgs = get_v51_configs("small6")

    run_names = [
        "V51_Abl_HepiLegacy_BF16",
        "V51_Abl_HepiFixed_BF16",
        "V51_Hipp_BF16",
        "V51_Hipp_BitNet",
        "Ext_GatedDeltaNet_BF16",
        "Ext_RoPE_Transformer_BF16",
    ]
    if smoke:
        run_names = ["V51_Hipp_BitNet"]

    results = {}
    for name in run_names:
        cfg = cfgs[name]
        tcfg = TrainConfig(
            steps=4 if smoke else 3000,
            batch_size=16,
            grad_accum=2,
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
        (out_dir / "part1_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_part2_base12m(device: torch.device, smoke: bool = False) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 2: base (12M) Full-Epoch Flagships + ZeroStatic Neural-OOD + External Baselines")
    print("#" * 84)
    out_dir = OUT_ROOT / "part2_base12m"
    splits, prior_a, prior_b, prior_full = _load_priors_and_splits(device)
    cfgs = get_v51_configs("base")

    run_names = [
        "V51_Hipp_BF16",
        "V51_Hipp_BitNet",
        "V51_ZeroStatic_BitNet",
        "Ext_GatedDeltaNet_BF16",
        "Ext_RoPE_Transformer_BF16",
    ]
    if smoke:
        run_names = ["V51_ZeroStatic_BitNet"]

    results = {}
    for name in run_names:
        cfg = cfgs[name]
        tcfg = TrainConfig(
            steps=4 if smoke else 3000,
            batch_size=16,
            grad_accum=2,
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

    if not smoke:
        (out_dir / "part2_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_part3_large29m(device: torch.device, smoke: bool = False) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 3: large (28.5M) Iso-Token Scaling Point #3 (BF16, 7.94 MB BitNet, GatedDeltaNet)")
    print("#" * 84)
    out_dir = OUT_ROOT / "part3_large29m"
    splits, prior_a, prior_b, prior_full = _load_priors_and_splits(device)
    cfgs = get_v51_configs("large")

    run_names = [
        "V51_Hipp_BF16",
        "V51_Hipp_BitNet",
        "Ext_GatedDeltaNet_BF16",
    ]
    if smoke:
        run_names = ["V51_Hipp_BitNet"]

    results = {}
    for name in run_names:
        cfg = cfgs[name]
        tcfg = TrainConfig(
            steps=4 if smoke else 3000,
            batch_size=8,
            grad_accum=4,   # Exact same 32,768 bytes/step as small6 & base!
            seq_len=1024,
            lr=1.0e-3,      # Standard width-scaled LR for 8L d=512 stability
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
            run_id=f"large_{name}",
        )
        results[name] = res

    if not smoke:
        (out_dir / "part3_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# PART 4: Public OOD BPB, ZeroStatic Toggle, EPZ2 Export, C++ AVX-512 & Multi-Scale AC
# ---------------------------------------------------------------------------

def _load_ckpt(
    ckpt_path: Path,
    device: torch.device,
    override_ood_gate: Optional[bool] = None,
    override_long_window: Optional[int] = None,
    override_ood_thr: Optional[float] = None,
) -> EPBitNetModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    if override_ood_gate is not None:
        cfg.use_ood_adaptive_gate = override_ood_gate
    if override_long_window is not None:
        cfg.episodic_long_window = override_long_window
    if override_ood_thr is not None:
        cfg.ood_gate_threshold = override_ood_thr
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
            if model.cfg.backbone_type == "transformer" and eff_len > 1024:
                # Fair chunked evaluation at Transformer's training length L=1024 (zero RoPE OOD!)
                h_logits = []
                for cs in range(0, eff_len, 1024):
                    ce = min(cs + 1024, eff_len)
                    lc, st = model(x_t[:, cs:ce], prior=prior if model.needs_prior() else None)
                    h_logits.append(lc)
                logits = torch.cat(h_logits, dim=1)
            else:
                logits, st = model(x_t, prior=prior if model.needs_prior() else None)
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


def _parse_e2e_line(line: str) -> dict:
    out: dict = {}
    for m in re.finditer(r"(\w+)=([-\w\.]+)", line):
        k, v = m.group(1), m.group(2)
        try:
            out[k] = float(v) if "." in v else int(v)
        except ValueError:
            out[k] = v
    pm = re.search(r"prof_us\(([^)]+)\)", line)
    if pm:
        prof = {}
        for m in re.finditer(r"(\w+)=([0-9\.]+)", pm.group(1)):
            prof[m.group(1)] = float(m.group(2))
        out["prof_us"] = prof
    return out


def run_part4_eval_and_epzip(device: torch.device) -> Dict:
    print("\n" + "#" * 84)
    print("# PART 4: Public OOD BPB, ZeroStatic Toggle, EPZ2 Export, C++ AVX-512 & Multi-Scale AC")
    print("#" * 84)
    out_dir = OUT_ROOT / "part4_eval_ac"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpora = build_or_load_public_ood(262_144)
    zdict = build_or_load_enwik8_zstd_dict()
    prior_gpu = CompactByteNgramPrior.load(PRIOR_FULL_PATH, map_location=device)
    prior_cpu = CompactByteNgramPrior.load(PRIOR_FULL_PATH, map_location="cpu")
    amp_dtype, _ = resolve_amp(device, "bf16")

    # --- 4A. Public Standard 5-Domain OOD Evaluation (L=2048 over full 256 KB per domain!) ---
    print("\n=== [4A] 5-Domain Public Standard OOD Evaluation (L=2048 over 256 KB / domain) ===")
    ood_eval_specs = [
        ("base_Ext_RoPE_Transformer_BF16", OUT_ROOT / "part2_base12m" / "base_Ext_RoPE_Transformer_BF16_best.pt", None, None),
        ("base_Ext_GatedDeltaNet_BF16",    OUT_ROOT / "part2_base12m" / "base_Ext_GatedDeltaNet_BF16_best.pt", None, None),
        ("base_V51_Hipp_BF16",             OUT_ROOT / "part2_base12m" / "base_V51_Hipp_BF16_best.pt", None, None),
        ("base_V51_Hipp_BitNet",           OUT_ROOT / "part2_base12m" / "base_V51_Hipp_BitNet_best.pt", None, None),
        ("base_V51_ZeroStatic_NoOODGate",  OUT_ROOT / "part2_base12m" / "base_V51_ZeroStatic_BitNet_best.pt", False, None),
        ("base_V51_ZeroStatic_BitNet",     OUT_ROOT / "part2_base12m" / "base_V51_ZeroStatic_BitNet_best.pt", True, None),
        ("large_Ext_GatedDeltaNet_BF16",   OUT_ROOT / "part3_large29m" / "large_Ext_GatedDeltaNet_BF16_best.pt", None, None),
        ("large_V51_Hipp_BF16",            OUT_ROOT / "part3_large29m" / "large_V51_Hipp_BF16_best.pt", None, None),
        ("large_V51_Hipp_BitNet",          OUT_ROOT / "part3_large29m" / "large_V51_Hipp_BitNet_best.pt", None, None),
    ]
    ood_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    domains = list(corpora.keys())
    print(f"{'Model':32s} | " + " | ".join(f"{d[:12]:>12s}" for d in domains))
    print("-" * 108)
    for label, ckpt_p, ood_ov, lw_ov in ood_eval_specs:
        if not ckpt_p.exists():
            print(f"  [SKIP] Missing {ckpt_p}")
            continue
        m = _load_ckpt(ckpt_p, device, override_ood_gate=ood_ov, override_long_window=lw_ov)
        if m.cfg.backbone_type == "delta_ssm":
            from gpu_triton import accelerate_v5_model
            accelerate_v5_model(m, mode="train", dot_precision="tf32")
        ood_table[label] = {}
        vals = []
        for dom, raw in corpora.items():
            r = _eval_corpus_bpb(m, prior_gpu, raw, seq_len=2048, device=device, amp_dtype=amp_dtype)
            ood_table[label][dom] = r
            vals.append(f"{r['bpb']:7.4f}({r['ood_tau']:.2f})")
        print(f"{label:32s} | " + " | ".join(f"{v:>12s}" for v in vals))
        del m
        torch.cuda.empty_cache()

    # Also evaluate full 5 MB enwik8 test at L=2048 for all V5.1 flagships (length extrapolation check!)
    print("\n=== [4A-2] Full 5 MB enwik8 Test Evaluation at L=2048 (2x Training Length Extrapolation) ===")
    splits = load_enwik8_splits(DATA_DIR, train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    test_2048 = {}
    for label, ckpt_p in [
        ("small6_V51_Hipp_BF16",       OUT_ROOT / "part1_small6" / "small6_V51_Hipp_BF16_best.pt"),
        ("small6_V51_Hipp_BitNet",     OUT_ROOT / "part1_small6" / "small6_V51_Hipp_BitNet_best.pt"),
        ("base_V51_Hipp_BF16",         OUT_ROOT / "part2_base12m" / "base_V51_Hipp_BF16_best.pt"),
        ("base_V51_Hipp_BitNet",       OUT_ROOT / "part2_base12m" / "base_V51_Hipp_BitNet_best.pt"),
        ("base_V51_ZeroStatic_BitNet", OUT_ROOT / "part2_base12m" / "base_V51_ZeroStatic_BitNet_best.pt"),
        ("large_V51_Hipp_BF16",        OUT_ROOT / "part3_large29m" / "large_V51_Hipp_BF16_best.pt"),
        ("large_V51_Hipp_BitNet",      OUT_ROOT / "part3_large29m" / "large_V51_Hipp_BitNet_best.pt"),
    ]:
        if not ckpt_p.exists():
            continue
        m = _load_ckpt(ckpt_p, device)
        from gpu_triton import accelerate_v5_model
        accelerate_v5_model(m, mode="train", dot_precision="tf32")
        ev = evaluate_bpb(m, splits.test, prior_gpu if m.needs_prior() else None, batch_size=4, seq_len=2048, device=device, max_batches=0, amp_dtype=amp_dtype)
        test_2048[label] = round(ev["bpb"], 4)
        print(f"  {label:30s} | Full 5 MB Test BPB (L=2048) = {ev['bpb']:.4f}")
        del m
        torch.cuda.empty_cache()

    # --- 4B. Export All 4 BitNet Models to Real 2-Bit EPZ2 `.epzmodel` & Verify C++ AVX-512 Parity ---
    print("\n=== [4B] Export 2-Bit EPZ2 Models & C++ AVX-512 Parity + Throughput Audit ===")
    export_specs = [
        ("small6_V51_Hipp_BitNet",     OUT_ROOT / "part1_small6" / "small6_V51_Hipp_BitNet_best.pt", PRIOR_FULL_PATH),
        ("base_V51_Hipp_BitNet",       OUT_ROOT / "part2_base12m" / "base_V51_Hipp_BitNet_best.pt", PRIOR_FULL_PATH),
        ("base_V51_ZeroStatic_BitNet", OUT_ROOT / "part2_base12m" / "base_V51_ZeroStatic_BitNet_best.pt", None),
        ("large_V51_Hipp_BitNet",      OUT_ROOT / "part3_large29m" / "large_V51_Hipp_BitNet_best.pt", PRIOR_FULL_PATH),
    ]
    exported_models: Dict[str, dict] = {}
    env_default = _winlibs_env()
    for label, ckpt_p, prior_p in export_specs:
        if not ckpt_p.exists():
            continue
        epz_path = out_dir / f"{label}.epzmodel"
        info = export_model(ckpt_p, prior_p, epz_path)

        # Verify exact PyTorch CPU vs C++ AVX-512 parity on 512 bytes of enwik8_test
        m_cpu = _load_ckpt(ckpt_p, torch.device("cpu"))
        sample_512 = corpora["enwik8_test"][:512]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_b = td_p / "in512.bin"
            out_f = td_p / "out.f32"
            in_b.write_bytes(sample_512)
            st = m_cpu.init_inference_state(1, torch.device("cpu"), torch.float32, prior=prior_cpu if m_cpu.needs_prior() else None)
            pt_l = []
            with torch.no_grad():
                for b in sample_512:
                    lt, st = m_cpu.forward_step(torch.tensor([b], dtype=torch.long), st, prior=prior_cpu if m_cpu.needs_prior() else None)
                    pt_l.append(lt[0].numpy())
            pt_arr = np.stack(pt_l, axis=0)
            subprocess.run(
                [str(EPZIP_EXE), "verify-logits", str(epz_path), str(in_b), str(out_f), "avx512", "1"],
                capture_output=True, text=True, env=env_default, check=True,
            )
            cpp_arr = np.frombuffer(out_f.read_bytes(), dtype=np.float32).reshape(len(sample_512), 256).copy()
            diff = np.abs(pt_arr - cpp_arr)
            t0_err = float(diff[0].max())
            mean_err = float(diff.mean())
            # BPB parity
            y_idx = np.frombuffer(sample_512[1:], dtype=np.uint8).copy()
            pt_bpb = float(F.cross_entropy(torch.from_numpy(pt_arr[:-1]), torch.from_numpy(y_idx.astype(np.int64))).item() / LN2)
            cpp_bpb = float(F.cross_entropy(torch.from_numpy(cpp_arr[:-1]), torch.from_numpy(y_idx.astype(np.int64))).item() / LN2)
            bpb_diff = abs(pt_bpb - cpp_bpb)
            assert t0_err < 1e-4 and bpb_diff < 5e-3, f"Parity failed on {label}: t0={t0_err}, bpb_diff={bpb_diff}"

            # 1-core & 16-stream throughput benchmark (on 2048 B enwik8)
            in_2k = td_p / "in2k.bin"
            in_2k.write_bytes(corpora["enwik8_test"][:4096])
            e2e_1c = _parse_e2e_line(
                subprocess.run(
                    [str(EPZIP_EXE), "bench-e2e", str(epz_path), str(in_2k), "2048", "avx512", "1"],
                    capture_output=True, text=True, env=env_default, check=True,
                ).stdout.strip()
            )
            e2e_fp32 = _parse_e2e_line(
                subprocess.run(
                    [str(EPZIP_EXE), "bench-e2e", str(epz_path), str(in_2k), "2048", "fp32", "1"],
                    capture_output=True, text=True, env=env_default, check=True,
                ).stdout.strip()
            )
            batch_16 = _parse_e2e_line(
                subprocess.run(
                    [str(EPZIP_EXE), "bench-batch", str(epz_path), str(in_2k), "16", "1024", "avx512"],
                    capture_output=True, text=True, env=env_default, check=True,
                ).stdout.strip()
            )

        info.update({
            "t0_logit_err": t0_err,
            "mean_logit_err": mean_err,
            "pt_bpb_512": round(pt_bpb, 4),
            "cpp_bpb_512": round(cpp_bpb, 4),
            "bpb_diff_512": round(bpb_diff, 6),
            "avx512_1c_Bps": e2e_1c.get("enc_Bps", 0.0),
            "fp32_1c_Bps": e2e_fp32.get("enc_Bps", 0.0),
            "speedup_1c_vs_fp32": round(e2e_1c.get("enc_Bps", 0.0) / max(e2e_fp32.get("enc_Bps", 1e-6), 1e-6), 2),
            "avx512_16s_Bps": batch_16.get("enc_Bps", 0.0),
            "prof_us": e2e_1c.get("prof_us", {}),
        })
        exported_models[label] = info
        print(
            f"  [PASS] {label:28s} | {info['total_file_mb']:.3f} MB | t0={t0_err:.2e} bpb_diff={bpb_diff:.5f} | "
            f"AVX512 1c={info['avx512_1c_Bps']:.0f} B/s ({info['speedup_1c_vs_fp32']:.2f}x vs FP32) | 16-stream={info['avx512_16s_Bps']:.0f} B/s"
        )
        del m_cpu

    # Also run kernel microbenchmark on large 28.5M (d=512, ffn=1408)
    large_epz = out_dir / "large_V51_Hipp_BitNet.epzmodel"
    large_kernel_bench = ""
    if large_epz.exists():
        large_kernel_bench = subprocess.run(
            [str(EPZIP_EXE), "bench-kernels", str(large_epz), "1"],
            capture_output=True, text=True, env=env_default, check=True,
        ).stdout.strip()
        print("\n" + large_kernel_bench)

    # --- 4C. Multi-Scale Real Bit-Exact AC Compression (1 KB, 8 KB, 64 KB, 256 KB) vs PPMd & zstd ---
    print("\n=== [4C] Multi-Scale SHA-256 Bit-Exact AC: Short-Only vs Dual-Scale 64KB vs PPMd / zstd / lzma ===")
    multiscale_results: Dict[str, Dict[str, Dict[str, dict]]] = {}
    sizes = [1024, 8192, 65536, 262144]

    # Models to evaluate via blazing-fast C++ AVX-512 epzip.exe (100% SHA-256 bit-exact compress+decompress!)
    epzip_bench_list = [
        ("V51_Base12M_ShortOnly",   out_dir / "base_V51_Hipp_BitNet.epzmodel",       0),
        ("V51_Base12M_DualScale",   out_dir / "base_V51_Hipp_BitNet.epzmodel",       65536),
        ("V51_ZeroStatic12M_Dual",  out_dir / "base_V51_ZeroStatic_BitNet.epzmodel", 65536),
        ("V51_Large29M_DualScale",  out_dir / "large_V51_Hipp_BitNet.epzmodel",      65536),
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for sz in sizes:
            sz_key = f"{sz // 1024}KB"
            multiscale_results[sz_key] = {}
            print(f"\n--- Packet / File Size: {sz_key} ({sz:,} bytes) ---")

            def _bench_one_domain(dom: str):
                chunk = corpora[dom][:sz]
                sha_orig = hashlib.sha256(chunk).hexdigest()
                in_file = td_p / f"{dom}_{sz_key}.bin"
                in_file.write_bytes(chunk)

                ext = benchmark_external_compressors(chunk, zdict)
                dom_res = {"external": ext, "epzip": {}}

                for m_label, epz_p, lw in epzip_bench_list:
                    if not epz_p.exists():
                        continue
                    env_run = _winlibs_env(long_window_override=lw)
                    out_epz = td_p / f"{m_label}_{dom}_{sz_key}.epz"
                    out_dec = td_p / f"{m_label}_{dom}_{sz_key}.dec"

                    c_out = subprocess.run(
                        [str(EPZIP_EXE), "compress", str(epz_p), str(in_file), str(out_epz), "avx512", "1"],
                        capture_output=True, text=True, env=env_run, check=True,
                    ).stdout.strip()
                    subprocess.run(
                        [str(EPZIP_EXE), "decompress", str(epz_p), str(out_epz), str(out_dec), "avx512", "1"],
                        capture_output=True, text=True, env=env_run, check=True,
                    )
                    sha_dec = hashlib.sha256(out_dec.read_bytes()).hexdigest()
                    assert sha_dec == sha_orig, f"SHA-256 mismatch for {m_label} on {dom} {sz_key}!"

                    arc_bytes = out_epz.stat().st_size
                    bit_bytes = arc_bytes - 12
                    bpb = round(bit_bytes * 8.0 / sz, 4)
                    m_bps = re.search(r"\(([0-9\.]+)\s*B/s", c_out)
                    enc_bps = float(m_bps.group(1)) if m_bps else 0.0
                    dom_res["epzip"][m_label] = {
                        "bytes": bit_bytes,
                        "archive_bytes": arc_bytes,
                        "bpb": bpb,
                        "enc_Bps": enc_bps,
                        "sha256_exact": True,
                    }
                return dom, dom_res

            with ThreadPoolExecutor(max_workers=len(corpora)) as pool:
                dom_outputs = list(pool.map(_bench_one_domain, list(corpora.keys())))

            for dom, dom_res in dom_outputs:
                multiscale_results[sz_key][dom] = dom_res
                ext = dom_res["external"]
                p_ppmd8 = ext["ppmd_o8"]["packed_bpb"]
                p_ppmd16 = ext["ppmd_o16"]["packed_bpb"]
                p_zstd = ext["zstd_19_cold"]["bpb"]
                p_zdict = ext["zstd_19_dict1p4m"]["bpb"]
                p_sh = dom_res["epzip"].get("V51_Base12M_ShortOnly", {}).get("bpb", float("nan"))
                p_ds = dom_res["epzip"].get("V51_Base12M_DualScale", {}).get("bpb", float("nan"))
                p_zs = dom_res["epzip"].get("V51_ZeroStatic12M_Dual", {}).get("bpb", float("nan"))
                p_lg = dom_res["epzip"].get("V51_Large29M_DualScale", {}).get("bpb", float("nan"))
                print(
                    f"  {dom:17s} | zstd19={p_zstd:.3f} zstd+D={p_zdict:.3f} PPMd8={p_ppmd8:.3f} PPMd16={p_ppmd16:.3f} | "
                    f"12M-Sh={p_sh:.3f} 12M-DS={p_ds:.3f} ZeroSt={p_zs:.3f} 29M-DS={p_lg:.3f}"
                )

    summary = {
        "ood_bpb_L2048": ood_table,
        "enwik8_full5mb_L2048": test_2048,
        "epz2_exports": exported_models,
        "large_kernel_bench": large_kernel_bench,
        "multiscale_ac": multiscale_results,
    }
    (out_dir / "part4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Part 4 complete -> {out_dir / 'part4_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet v5.1 Plan A Full Suite")
    parser.add_argument("--part", type=str, default="all", choices=["part1", "part2", "part3", "part4", "all"])
    parser.add_argument("--smoke", action="store_true", help="4-step fast sanity check")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v5.1-scaling] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    if args.part in ("part1", "all"):
        run_part1_small6(device, smoke=args.smoke)
    if args.part in ("part2", "all"):
        run_part2_base12m(device, smoke=args.smoke)
    if args.part in ("part3", "all"):
        run_part3_large29m(device, smoke=args.smoke)
    if args.part in ("part4", "all") and not args.smoke:
        run_part4_eval_and_epzip(device)


if __name__ == "__main__":
    main()
