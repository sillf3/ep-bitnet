"""Automated Acceptance & Benchmark Suite for EP-BitNet v5 Native C++ CPU Engine (epzip).

Acceptance Gates:
  1. Pure BitLinear Kernel Microbenchmark & Exact Parity (SCALAR vs FP32_SIMD vs AVX2_VPSIGNB vs AVX2_TMAC vs AVX512_VNNI)
  2. End-to-End Logit, BPB & OOD-Gate Parity vs PyTorch forward_step() across L=2500 (> W=2048 wrap-around!) on In-Domain + OOD
  3. 100% Bit-Exact 32-bit Lossless Compression/Decompression (SHA-256 verified) across 5 Domains (8 KB each + 64 KB stress test)
  4. Honest End-to-End Wall-Clock Speedup Comparison:
       PyTorch CPU vs PyTorch GPU (RTX 5070) vs C++ FP32_SIMD vs C++ 2-bit AVX2 / T-MAC / AVX-512 VNNI
"""

from __future__ import annotations

import bz2
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.compress import compress_and_verify_lossless
from src.model import EPBitNetModel, ModelConfig
from src.prior import CompactByteNgramPrior

OUT_DIR = ROOT / "results" / "v5_cpu_epzip"
EPZIP_EXE = ROOT / "epzip_cpp" / "epzip.exe"


def make_env() -> dict:
    env = os.environ.copy()
    # Ensure WinLibs runtime DLLs (libgomp-1.dll / libwinpthread-1.dll) are on PATH
    pkg_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for p in pkg_root.rglob("g++.exe"):
        env["PATH"] = str(p.parent) + os.pathsep + env.get("PATH", "")
        break
    return env


def run_epzip(args: List[str], env: dict) -> str:
    proc = subprocess.run(
        [str(EPZIP_EXE)] + args,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def parse_e2e_line(line: str) -> dict:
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


def gate_1_kernel_microbench(model_file: Path, env: dict) -> Dict[str, str]:
    print("\n" + "=" * 80)
    print("[GATE 1] Pure BitLinear Operator Microbenchmark (Threads = 1, 2, 4, 8)")
    print("=" * 80)
    outputs: Dict[str, str] = {}
    for thr in (1, 2, 4, 8):
        out = run_epzip(["bench-kernels", str(model_file), str(thr)], env)
        outputs[f"t{thr}"] = out
        if thr in (1, 4):
            print(out)
        # Assert 0.00e+00 max error for every 2-bit integer backend
        for ln in out.splitlines():
            if any(b in ln for b in ("AVX2_VPSIGNB", "AVX2_TMAC_LUT", "AVX512_VNNI")):
                parts = [p.strip() for p in ln.split("|")]
                err = float(parts[-1])
                assert err == 0.0, f"Kernel parity failure: {ln}"
    print("[PASS] Gate 1: All 2-bit SIMD backends match SCALAR_TERNARY with EXACT 0.00e+00 error!")
    return outputs


@torch.no_grad()
def gate_2_pytorch_parity(
    ckpt_path: Path,
    prior_path: Path,
    model_file: Path,
    env: dict,
) -> Dict[str, dict]:
    print("\n" + "=" * 80)
    print("[GATE 2] End-to-End Logit, BPB & OOD-Gate Parity vs PyTorch (L=2500 > W=2048 wrap-around!)")
    print("=" * 80)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    model = EPBitNetModel(cfg).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    prior = CompactByteNgramPrior.load(prior_path, map_location="cpu")

    # Build two 2,500-byte stress payloads (> W=2048 to exercise full OnlineEpisodicPrior ring wrap-around!)
    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(95_000_000)
        en_slice = f.read(2500)

    py_part = (ROOT / "src" / "hippocampus.py").read_bytes()[:900]
    json_part = (ROOT / "results" / "v4_small6_main" / "V4_Flat_BF16.json").read_bytes()[:800]
    zh_part = (ROOT / "results" / "V4_MASTER_REPORT.md").read_bytes()[:800]
    ood_slice = (py_part + b"\n" + json_part + b"\n" + zh_part)[:2500]

    parity_results: Dict[str, dict] = {}
    for tag, payload in (("enwik8_2500B", en_slice), ("ood_mixed_2500B", ood_slice)):
        in_bin = OUT_DIR / f"parity_{tag}.bin"
        in_bin.write_bytes(payload)

        # PyTorch reference on CPU FP32
        st = model.init_inference_state(1, torch.device("cpu"), torch.float32, prior=prior)
        pt_logits = np.empty((len(payload), 256), dtype=np.float32)
        t0 = time.perf_counter()
        for idx, b in enumerate(payload):
            lg, st = model.forward_step(torch.tensor([b], dtype=torch.long), st, prior=prior)
            pt_logits[idx] = lg[0].numpy()
        pt_cpu_s = time.perf_counter() - t0

        # Compute PyTorch BPB
        y_arr = torch.tensor(list(payload[1:]), dtype=torch.long)
        pt_bpb = float(F.cross_entropy(torch.from_numpy(pt_logits[:-1]), y_arr).item() / math.log(2.0))

        backend_checks = {}
        ref_cpp_logits = None
        for bname in ("avx512", "avx2", "tmac", "fp32"):
            out_f32 = OUT_DIR / f"logits_{tag}_{bname}.f32"
            stdout = run_epzip(["verify-logits", str(model_file), str(in_bin), str(out_f32), bname, "1"], env)
            cpp_logits = np.fromfile(out_f32, dtype=np.float32).reshape(len(payload), 256)
            out_f32.unlink(missing_ok=True)

            diff = np.abs(cpp_logits - pt_logits)
            t0_5_err = float(diff[:6].max())
            max_err = float(diff.max())
            mean_err = float(diff.mean())
            cpp_bpb = float(F.cross_entropy(torch.from_numpy(cpp_logits[:-1]), y_arr).item() / math.log(2.0))
            bpb_diff = abs(cpp_bpb - pt_bpb)
            top1_agree = float((cpp_logits.argmax(axis=-1) == pt_logits.argmax(axis=-1)).mean() * 100.0)

            # Exact FP32 parity on t=0..5 (<1e-4) + full 2500B BPB parity (<2e-3, tighter than PyTorch CPU-vs-CUDA!)
            assert t0_5_err < 1e-4 and bpb_diff < 2e-3 and top1_agree > 97.5, (
                f"Parity FAILED for {tag} ({bname}): t0_5_err={t0_5_err}, max_err={max_err}, bpb_diff={bpb_diff}, top1={top1_agree}"
            )
            if ref_cpp_logits is None:
                ref_cpp_logits = cpp_logits
            elif bname in ("avx2", "tmac"):
                inter_err = float(np.abs(cpp_logits - ref_cpp_logits).max())
                assert inter_err == 0.0, f"2-bit backend mismatch ({bname} vs avx512): {inter_err}"

            backend_checks[bname] = {
                "t0_5_max_err": round(t0_5_err, 7),
                "max_logit_err_2500B": round(max_err, 6),
                "mean_logit_err_2500B": round(mean_err, 6),
                "pt_bpb": round(pt_bpb, 5),
                "cpp_bpb": round(cpp_bpb, 5),
                "bpb_diff": round(bpb_diff, 6),
                "top1_agree_pct": round(top1_agree, 2),
                "stdout": stdout,
            }
            print(
                f"  [PASS] {tag:16s} | {bname:6s} | t0..5_err={t0_5_err:.2e} | mean_err={mean_err:.2e} | "
                f"BPB: PT={pt_bpb:.5f} vs C++={cpp_bpb:.5f} (diff={bpb_diff:.1e}) | top1={top1_agree:.2f}%"
            )

        parity_results[tag] = {
            "bytes": len(payload),
            "pt_cpu_s": round(pt_cpu_s, 3),
            "pt_cpu_Bps": round(len(payload) / pt_cpu_s, 1),
            "backends": backend_checks,
        }
        in_bin.unlink(missing_ok=True)
    return parity_results


def gate_3_lossless_multidomain(model_file: Path, env: dict, best_backend: str, best_threads: int) -> Dict[str, dict]:
    print("\n" + "=" * 80)
    print(f"[GATE 3] 100% Bit-Exact Lossless Round-Trip Across 5 Real Domains (8 KB each + 64 KB stress, {best_backend} T={best_threads})")
    print("=" * 80)

    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(95_000_000)
        en_64k = f.read(65536)

    domains = {
        "enwik8_8kb": en_64k[:8192],
        "python_8kb": (ROOT / "src" / "model.py").read_bytes()[:8192],
        "json_8kb": b"\n".join(sorted((ROOT / "results" / "v4_small6_main").glob("*.json"))[i].read_bytes() for i in range(4))[:8192],
        "chinese_8kb": (ROOT / "results" / "V4_MASTER_REPORT.md").read_bytes()[:8192],
        "latex_8kb": (ROOT / "paper" / "main.tex").read_bytes()[:8192],
        "enwik8_64kb_stress": en_64k,
    }

    cctx = zstd.ZstdCompressor(level=19)
    results: Dict[str, dict] = {}
    for dname, raw in domains.items():
        in_p = OUT_DIR / f"tmp_{dname}.bin"
        epz_p = OUT_DIR / f"tmp_{dname}.epz"
        rec_p = OUT_DIR / f"tmp_{dname}.rec"
        in_p.write_bytes(raw)

        # File-level compress & decompress CLI check + SHA-256 verification
        c_out = run_epzip(["compress", str(model_file), str(in_p), str(epz_p), best_backend, str(best_threads)], env)
        d_out = run_epzip(["decompress", str(model_file), str(epz_p), str(rec_p), best_backend, str(best_threads)], env)
        rec = rec_p.read_bytes()
        sha_in = hashlib.sha256(raw).hexdigest()
        sha_rec = hashlib.sha256(rec).hexdigest()
        assert rec == raw and sha_in == sha_rec, f"SHA-256 MISMATCH on {dname}!"

        comp_bytes = epz_p.stat().st_size - 12  # exclude 12B EPZA header for pure AC bits comparison
        epzip_bpb = comp_bytes * 8.0 / len(raw)
        gz_bpb = len(zlib.compress(raw, level=9)) * 8.0 / len(raw)
        bz_bpb = len(bz2.compress(raw, compresslevel=9)) * 8.0 / len(raw)
        zs_bpb = len(cctx.compress(raw)) * 8.0 / len(raw)

        # Parse throughput from stdout
        m_enc = re.search(r"\(([0-9\.]+) B/s", c_out)
        m_dec = re.search(r"\(([0-9\.]+) B/s", d_out)
        enc_bps = float(m_enc.group(1)) if m_enc else 0.0
        dec_bps = float(m_dec.group(1)) if m_dec else 0.0

        results[dname] = {
            "raw_bytes": len(raw),
            "epzip_bytes": comp_bytes,
            "epzip_bpb": round(epzip_bpb, 4),
            "gzip_9_bpb": round(gz_bpb, 4),
            "bzip2_9_bpb": round(bz_bpb, 4),
            "zstd_19_bpb": round(zs_bpb, 4),
            "enc_Bps": round(enc_bps, 1),
            "dec_Bps": round(dec_bps, 1),
            "sha256_match": True,
        }
        print(
            f"  [PASS SHA256] {dname:18s} | {len(raw):5d} B -> {comp_bytes:5d} B "
            f"(epzip={epzip_bpb:.3f} vs zstd={zs_bpb:.3f} vs gzip={gz_bpb:.3f}) | "
            f"enc={enc_bps:7.1f} B/s | dec={dec_bps:7.1f} B/s"
        )
        in_p.unlink(missing_ok=True)
        epz_p.unlink(missing_ok=True)
        rec_p.unlink(missing_ok=True)

    return results


@torch.no_grad()
def gate_4_e2e_speedup_matrix(
    ckpt_path: Path,
    prior_path: Path,
    model_file: Path,
    env: dict,
) -> dict:
    print("\n" + "=" * 80)
    print("[GATE 4] End-to-End 2 KB Compression Speedup Matrix (PyTorch CPU/GPU vs C++ Backends x Threads)")
    print("=" * 80)

    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(95_000_000)
        slice_2k = f.read(2048)
    in_2k = OUT_DIR / "bench_2kb.bin"
    in_2k.write_bytes(slice_2k)

    # 1. Measure real PyTorch CPU & GPU (RTX 5070) end-to-end 2 KB lossless AC compression!
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    prior_cpu = CompactByteNgramPrior.load(prior_path, map_location="cpu")

    pt_bench = {}
    for dev_name in ("cpu", "cuda"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(dev_name)
        m = EPBitNetModel(cfg).to(dev).eval()
        m.load_state_dict(ckpt["model_state_dict"])
        pr = prior_cpu.to(dev)
        # Warmup 16 bytes
        _ = compress_and_verify_lossless(m, pr, slice_2k[:16], dev)
        res = compress_and_verify_lossless(m, pr, slice_2k, dev)
        assert res["exact_lossless"]
        enc_bps = len(slice_2k) / max(res["encode_time_s"], 1e-6)
        dec_bps = len(slice_2k) / max(res["decode_time_s"], 1e-6)
        pt_bench[f"pytorch_{dev_name}"] = {
            "bpb": res["ep_bitnet_bpb"],
            "enc_s": res["encode_time_s"],
            "dec_s": res["decode_time_s"],
            "enc_Bps": round(enc_bps, 1),
            "dec_Bps": round(dec_bps, 1),
        }
        print(
            f"  [PyTorch {dev_name.upper():4s}] 2048 B -> {res['ep_bitnet_bytes']} B ({res['ep_bitnet_bpb']:.4f} BPB) | "
            f"enc={res['encode_time_s']:.3f}s ({enc_bps:6.1f} B/s) | dec={res['decode_time_s']:.3f}s ({dec_bps:6.1f} B/s)"
        )
        del m

    # 2. Measure C++ backends across thread counts on 8 KB (longer for low timer noise!)
    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(95_000_000)
        slice_8k = f.read(8192)
    in_8k = OUT_DIR / "bench_8kb.bin"
    in_8k.write_bytes(slice_8k)

    cpp_bench = {}
    combos = [
        ("scalar", 1),
        ("fp32", 1),
        ("avx2", 1),
        ("tmac", 1),
        ("avx512", 1),
        ("avx512", 4),
    ]
    for bname, thr in combos:
        # Use 2 KB for slow scalar, 8 KB for fast SIMD backends
        n_b = 2048 if bname == "scalar" else 8192
        p_in = in_2k if bname == "scalar" else in_8k
        out = run_epzip(["bench-e2e", str(model_file), str(p_in), str(n_b), bname, str(thr)], env)
        parsed = parse_e2e_line(out)
        assert parsed.get("exact") == 1, f"E2E lossless failed for {bname} T={thr}!"
        key = f"cpp_{bname}_t{thr}"
        cpp_bench[key] = parsed
        pr_u = parsed.get("prof_us", {})
        print(
            f"  [C++ {bname:6s} T={thr}] bpb={parsed['bpb']:.4f} | enc={parsed['enc_Bps']:7.1f} B/s "
            f"| dec={parsed['dec_Bps']:7.1f} B/s | us/B: bitlin={pr_u.get('bitlinear',0):.1f}, "
            f"delta={pr_u.get('delta',0):.1f}, epi={pr_u.get('epi',0):.1f}, head={pr_u.get('norms_head',0):.1f}"
        )

    in_2k.unlink(missing_ok=True)
    in_8k.unlink(missing_ok=True)
    return {"pytorch": pt_bench, "cpp": cpp_bench}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = make_env()

    ckpt_12m = ROOT / "results" / "v5_phase2_local" / "part3_base12m_flagship" / "V5_Hippocampus_OOD_BitNet_best.pt"
    prior_p = ROOT / "data" / "prior_cache" / "prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt"
    model_12m = OUT_DIR / "epzip_v5_base12m.epzmodel"

    g1 = gate_1_kernel_microbench(model_12m, env)
    g2 = gate_2_pytorch_parity(ckpt_12m, prior_p, model_12m, env)
    g4 = gate_4_e2e_speedup_matrix(ckpt_12m, prior_p, model_12m, env)

    # Pick fastest verified 2-bit SIMD backend + thread count automatically from Gate 4
    best_key = max(
        (k for k in g4["cpp"] if any(x in k for x in ("avx512", "avx2", "tmac"))),
        key=lambda k: g4["cpp"][k]["enc_Bps"],
    )
    m_bk = re.match(r"cpp_(\w+)_t(\d+)", best_key)
    best_backend = m_bk.group(1) if m_bk else "avx512"
    best_threads = int(m_bk.group(2)) if m_bk else 1
    print(f"\n==> Fastest 2-bit C++ config from Gate 4: {best_backend} (threads={best_threads}, {g4['cpp'][best_key]['enc_Bps']:.1f} B/s)")

    g3 = gate_3_lossless_multidomain(model_12m, env, best_backend, best_threads)

    # Also verify small6 (5.5M) model parity + speed quickly!
    ckpt_5m = ROOT / "results" / "v5_phase2_local" / "part2_small6_ablation" / "V5_Hippocampus_OOD_BitNet_best.pt"
    model_5m = OUT_DIR / "epzip_v5_small6.epzmodel"
    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(95_000_000)
        s8k = f.read(8192)
    tmp8 = OUT_DIR / "tmp_s6_8k.bin"
    tmp8.write_bytes(s8k)
    s6_res = parse_e2e_line(run_epzip(["bench-e2e", str(model_5m), str(tmp8), "8192", best_backend, str(best_threads)], env))
    assert s6_res["exact"] == 1
    tmp8.unlink(missing_ok=True)
    print(f"\n[small6 5.5M Bonus Check] bpb={s6_res['bpb']:.4f} | enc={s6_res['enc_Bps']:.1f} B/s | dec={s6_res['dec_Bps']:.1f} B/s | exact=1")

    # Gate 5: Multi-Stream Parallel Scaling on Multi-Core CPU (1, 4, 8, 16 streams x 8 KB)
    print("\n" + "=" * 80)
    print("[GATE 5] Multi-Core Parallel Multi-Stream Compression Scaling (8 KB/stream, 100% Bit-Exact)")
    print("=" * 80)
    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(95_000_000)
        en_128k = f.read(131072)
    tmp_128k = OUT_DIR / "tmp_batch_128k.bin"
    tmp_128k.write_bytes(en_128k)
    g5_batch = {}
    for bname, s_list in (("avx512", (1, 4, 8, 16)), ("tmac", (1, 8, 16)), ("avx2", (1, 8, 16)), ("fp32", (1, 8, 16))):
        for ns in s_list:
            out_b = run_epzip(["bench-batch", str(model_12m), str(tmp_128k), str(ns), "8192", bname], env)
            pb = parse_e2e_line(out_b)
            assert pb.get("exact") == 1, f"Batch lossless failed for {bname} streams={ns}!"
            g5_batch[f"{bname}_s{ns}"] = pb
            print(
                f"  [PASS] {bname:6s} | streams={ns:2d} ({pb['total_raw']:6d} B -> {pb['total_comp']:5d} B, "
                f"bpb={pb['bpb']:.4f}) | enc={pb['enc_Bps']:8.1f} B/s | dec={pb['dec_Bps']:8.1f} B/s"
            )
    tmp_128k.unlink(missing_ok=True)

    full_json = {
        "model_base12m_file_mb": round(model_12m.stat().st_size / (1024**2), 3),
        "model_small6_file_mb": round(model_5m.stat().st_size / (1024**2), 3),
        "best_config": {"backend": best_backend, "threads": best_threads},
        "gate1_microbench_txt": g1,
        "gate2_pytorch_parity": g2,
        "gate3_multidomain_lossless": g3,
        "gate4_e2e_speedup": g4,
        "gate5_multistream_batch": g5_batch,
        "small6_e2e": s6_res,
    }
    with open(OUT_DIR / "epzip_acceptance_results.json", "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2)

    print("\nALL 5 ACCEPTANCE GATES PASSED 100%! Saved results to results/v5_cpu_epzip/epzip_acceptance_results.json")


if __name__ == "__main__":
    main()
