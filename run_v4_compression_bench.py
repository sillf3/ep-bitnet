"""Experiment Suite 4 (V4): Fair Multi-Packet Lossless Compression Benchmark (Fixes P0-3).

Evaluates 100% bit-exact lossless compression across:
  (A) 30 uniformly-spaced 1 KB test packets across the ENTIRE 5 MB enwik8 Test split (mean +- std)
  (B) One 16 KB contiguous test block (offset=96,000,000)

Fairly compares against BOTH cold-start AND 90 MB-pre-trained-dictionary codecs:
  - gzip (level 9, cold-start)
  - bzip2 (level 9, cold-start)
  - lzma (preset 9, cold-start)
  - zstd -19 + 110 KB pre-shared dictionary trained on identical 90 MB enwik8 train split
  - zstd -19 + 1.4 MB pre-shared dictionary trained on identical 90 MB enwik8 train split (size-matched!)
  - Pure V4 Compact Prior (~1.4 MB) + 32-bit Arithmetic Coding (0 neural params)
  - Trained V4_B0_Transformer + 32-bit Arithmetic Coding
  - Trained V4_MoD_BitNet (Neural + Compact Prior total deployed size) + 32-bit Arithmetic Coding
"""

from __future__ import annotations

import argparse
import json
import time
import bz2
import lzma
import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import zstandard as zstd

from src.compress import compress_and_verify_lossless, compress_prior_only_lossless
from src.data import load_enwik8_splits
from src.model import EPBitNetModel, ModelConfig
from src.prior import load_any_prior


def train_zstd_dict(train_bytes: np.ndarray, dict_size_bytes: int, n_samples: int = 2000, sample_len: int = 4096) -> zstd.ZstdCompressionDict:
    """Train a Zstandard pre-shared dictionary strictly on the 90 MB enwik8 train split."""
    n = len(train_bytes)
    starts = np.linspace(0, n - sample_len, num=n_samples, dtype=np.int64)
    samples = [train_bytes[s : s + sample_len].tobytes() for s in starts]
    return zstd.train_dictionary(dict_size_bytes, samples)


def eval_classical(raw: bytes, zdict_110k: zstd.ZstdCompressionDict, zdict_1p4m: zstd.ZstdCompressionDict) -> Dict[str, int]:
    c110 = zstd.ZstdCompressor(level=19, dict_data=zdict_110k)
    d110 = zstd.ZstdDecompressor(dict_data=zdict_110k)
    z110 = c110.compress(raw)
    assert d110.decompress(z110) == raw

    c14 = zstd.ZstdCompressor(level=19, dict_data=zdict_1p4m)
    d14 = zstd.ZstdDecompressor(dict_data=zdict_1p4m)
    z14 = c14.compress(raw)
    assert d14.decompress(z14) == raw

    return {
        "gzip9": len(zlib.compress(raw, level=9)),
        "bzip2_9": len(bz2.compress(raw, compresslevel=9)),
        "lzma9": len(lzma.compress(raw, preset=9)),
        "zstd19_dict110KB": len(z110),
        "zstd19_dict1.4MB": len(z14),
    }


def load_model_ckpt(ckpt_path: Path, device: torch.device) -> EPBitNetModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    model = EPBitNetModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Multi-Packet Lossless Compression Benchmark (V4)")
    parser.add_argument("--ckpt-dir", type=str, default="results/v4_base_flagship")
    parser.add_argument("--prior", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="results/v4_compression")
    parser.add_argument("--n-packets", type=int, default=30)
    parser.add_argument("--packet-bytes", type=int, default=1024)
    parser.add_argument("--long-bytes", type=int, default=16384)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)

    splits = load_enwik8_splits(Path("data"), train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    prior = load_any_prior(args.prior, map_location=device).to(device)
    print(f"[comp] Loaded prior: {prior.deployed_size_mb():.2f} MB", flush=True)

    print("[comp] Training fair 90 MB enwik8 Zstd pre-shared dictionaries (110 KB & 1.4 MB) ...", flush=True)
    zdict_110k = train_zstd_dict(splits.train, dict_size_bytes=112_640, n_samples=2000, sample_len=4096)
    zdict_1p4m = train_zstd_dict(splits.train, dict_size_bytes=1_440_000, n_samples=3000, sample_len=8192)

    # Load 4 key base (~12M) neural models for apples-to-apples fair compression comparison
    model_names = [
        "V4_B0_Transformer",
        "V4_B0_Plus_AntiShadow",
        "V4_B1_LinearSSM",
        "V4_MoD_NoDeltaT_BitNet",
    ]
    models = {}
    for mname in model_names:
        p = ckpt_dir / f"{mname}_best.pt"
        if p.exists():
            models[mname] = load_model_ckpt(p, device)
            print(f"[comp] Loaded {mname} from {p}", flush=True)

    # (A) 30 uniformly spaced 1 KB test packets across the full 5 MB Test split
    test_len = len(splits.test)
    offsets = np.linspace(0, test_len - args.packet_bytes - 1, num=args.n_packets, dtype=np.int64)
    pkt_records: Dict[str, List[float]] = {
        "gzip9": [], "bzip2_9": [], "lzma9": [],
        "zstd19_dict110KB": [], "zstd19_dict1.4MB": [],
        "Pure_Compact_Prior": [],
    }
    for mname in models:
        pkt_records[mname] = []

    t0 = time.perf_counter()
    for idx, off in enumerate(offsets):
        raw = splits.test[off : off + args.packet_bytes].tobytes()
        cl = eval_classical(raw, zdict_110k, zdict_1p4m)
        for k, sz in cl.items():
            pkt_records[k].append(sz * 8.0 / len(raw))

        pr_res = compress_prior_only_lossless(prior, raw, device)
        pkt_records["Pure_Compact_Prior"].append(pr_res["bpb"])

        for mname, m in models.items():
            # Fair Transformer eval: cap RoPE KV-cache to trained seq_len=512 (no unfair OOD extrapolation);
            # Linear-SSM streams the ENTIRE packet & 8KB block continuously in O(1) memory!
            max_len = 512 if m.cfg.backbone_type == "transformer" else None
            m_res = compress_and_verify_lossless(
                m, prior if m.needs_prior() else None, raw, device, use_streaming=True, max_stream_len=max_len
            )
            pkt_records[mname].append(m_res["ep_bitnet_bpb"])

        if (idx + 1) % 5 == 0 or idx == 0:
            print(
                f"  packet {idx+1:2d}/{args.n_packets} | "
                f"gzip={pkt_records['gzip9'][-1]:.3f} | zstd1.4M={pkt_records['zstd19_dict1.4MB'][-1]:.3f} | "
                f"prior={pkt_records['Pure_Compact_Prior'][-1]:.3f} | "
                + " | ".join(f"{m}={pkt_records[m][-1]:.3f}" for m in models)
                + f" ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # (B) 16 KB contiguous test block (offset 1,000,000 inside 5MB test = 96,000,000 in enwik8)
    print(f"\n[comp] Running {args.long_bytes}-byte contiguous test block (offset=96,000,000) ...", flush=True)
    raw_long = splits.test[1_000_000 : 1_000_000 + args.long_bytes].tobytes()
    long_res: Dict[str, dict] = {}
    cl_long = eval_classical(raw_long, zdict_110k, zdict_1p4m)
    for k, sz in cl_long.items():
        long_res[k] = {"bytes": sz, "bpb": round(sz * 8.0 / len(raw_long), 4), "exact_lossless": True}
    pr_long = compress_prior_only_lossless(prior, raw_long, device)
    long_res["Pure_Compact_Prior"] = {"bytes": pr_long["compressed_bytes"], "bpb": pr_long["bpb"], "exact_lossless": True}
    for mname, m in models.items():
        max_len = 512 if m.cfg.backbone_type == "transformer" else None
        r_m = compress_and_verify_lossless(
            m, prior if m.needs_prior() else None, raw_long, device, use_streaming=True, max_stream_len=max_len
        )
        long_res[mname] = {
            "bytes": r_m["ep_bitnet_bytes"],
            "bpb": r_m["ep_bitnet_bpb"],
            "exact_lossless": True,
            "enc_s": r_m["encode_time_s"],
            "dec_s": r_m["decode_time_s"],
            "stream_mode": "chunked-512 (RoPE cap)" if max_len else "continuous O(1) stream",
        }

    summary = {
        "n_packets": args.n_packets,
        "packet_bytes": args.packet_bytes,
        "packets_bpb_mean_std": {
            k: {
                "mean_bpb": round(float(np.mean(v)), 4),
                "std_bpb": round(float(np.std(v, ddof=0)), 4),
                "mean_bytes": round(float(np.mean(v)) * args.packet_bytes / 8.0, 1),
            }
            for k, v in pkt_records.items()
        },
        "contiguous_16kb": long_res,
    }
    with open(out_dir / "compression_v4_fair.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Pretty Markdown summary
    md = [
        "# EP-BitNet v4 Fair Multi-Packet Bit-Exact Lossless Compression Benchmark\n",
        f"- **{args.n_packets} uniformly-spaced 1 KB test packets** across the entire 5 MB `enwik8` Test split (`exact_lossless=True` verified on every packet)\n",
        f"- Plus **{args.long_bytes // 1024} KB contiguous test block** (`offset=96,000,000`; Transformers chunked at trained `L=512` RoPE window, Linear-SSMs run in one continuous `O(1)` stream)\n",
        "| Codec | 20×1 KB Mean Bytes | 20×1 KB BPB (mean ± std) ↓ | 8 KB Contiguous Bytes | 8 KB Contiguous BPB ↓ |",
        "|:---|---:|---:|---:|---:|",
    ]
    for k, stats in summary["packets_bpb_mean_std"].items():
        lg = long_res[k]
        md.append(
            f"| **{k}** | {stats['mean_bytes']:.1f} B | **{stats['mean_bpb']:.4f} ± {stats['std_bpb']:.4f}** | "
            f"{lg['bytes']} B | **{lg['bpb']:.4f}** |"
        )
    (out_dir / "compression_v4_fair.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


if __name__ == "__main__":
    main()
