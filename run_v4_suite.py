"""EP-BitNet v4 Local RTX 5070 Experiment Suite (Tier A).

Runs strictly controlled V4 experiments on full 90 MB enwik8 (5 MB Val / 5 MB Test)
using the ultra-compact Order-1-backed ~1.4 MB OOF statistical prior:
  - Stage 1 (small6_main):  13 V4 configs (~5.1M params, 6 layers; exact 6L MoD vs 4L Dense Iso-FLOP)
  - Stage 2 (small6_seeds): 3-seed significance (seeds 42, 137, 2026) on 6 headline variants
  - Stage 3 (base_flagship): 5 flagship ~12M base variants (total deployed ~4.4 MB for BitNet!)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import torch

from src.data import load_enwik8_splits
from src.model import get_v4_configs
from src.prior import build_or_load_compact_oof_priors
from src.train import TrainConfig, evaluate_prior_only_bpb, train_and_evaluate


SMALL6_MAIN_ORDER = [
    "V4_B0_Transformer",
    "V4_B0_Plus_AntiShadow",
    "V4_B1_LinearSSM",
    "V4_Flat_BF16",
    "V4_MoD_BF16",
    "V4_MoD_NoDeltaT_BF16",
    "V4_RandomMoD_BF16",
    "V4_Dense4L_BF16",
    "V4_MoD_BitNet",
    "V4_MoD_NoDeltaT_BitNet",
    "V4_Abl_NaiveCrutch",
    "V4_Abl_NoInitBias",
    "V4_Abl_NoPriorDrop",
    "V4_Abl_NoAuxLoss",
    "V4_Abl_FiLMOnly",
]

HEADLINE_6 = [
    "V4_B0_Transformer",
    "V4_B0_Plus_AntiShadow",
    "V4_B1_LinearSSM",
    "V4_Flat_BF16",
    "V4_MoD_NoDeltaT_BF16",
]

BASE_FLAGSHIP_5 = [
    "V4_B0_Transformer",
    "V4_B0_Plus_AntiShadow",
    "V4_B1_LinearSSM",
    "V4_Flat_BF16",
    "V4_MoD_NoDeltaT_BF16",
    "V4_Dense4L_BF16",
    "V4_MoD_NoDeltaT_BitNet",
]


def write_summary_md(results: List[dict], prior_val: float, prior_test: float, prior_mb: float, out_path: Path, title: str) -> None:
    lines = [
        f"# {title}\n",
        f"- **V4 Compact Statistical Prior (0..4-gram Order-1-backed Top-12, `{prior_mb:.2f} MB`)**: "
        f"Val BPB = `{prior_val:.4f}` | Test BPB = `{prior_test:.4f}`\n",
        "| Variant | Params (M) | Neural (MB) | Prior (MB) | **Total (MB)** | Val BPB ↓ | Test BPB ↓ | Active % (Pad %) | Eval kB/s ↑ | VRAM (MB) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        sz = r["size"]
        lines.append(
            f"| **{r['run_id']}** | {sz['total_params_m']:.2f} | {sz['packed_size_mb']:.2f} | "
            f"{sz.get('prior_deployed_mb', 0.0):.2f} | **{sz.get('total_deployed_mb', sz['packed_size_mb']):.2f}** | "
            f"**{r['best_val_bpb']:.4f}** | **{r['test_bpb']:.4f}** | "
            f"{r['active_compute_ratio']*100:.1f}% ({r.get('padded_compute_ratio', r['active_compute_ratio'])*100:.1f}%) | "
            f"{r['eval_bytes_per_sec']/1000:.1f} | {r['peak_vram_mb']:.0f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_seed_summary_md(results: List[dict], out_path: Path) -> None:
    grouped = defaultdict(list)
    for r in results:
        grouped[r["name"]].append(r)

    lines = [
        "# EP-BitNet v4 Multi-Seed Statistical Significance (90 MB enwik8, 5 MB Val / 5 MB Test)\n",
        "| Variant | Seeds | Total Size (MB) | Val BPB (mean ± std) ↓ | Test BPB (mean ± std) ↓ | Active % |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for name in HEADLINE_6:
        rs = grouped.get(name, [])
        if not rs:
            continue
        vals = [x["best_val_bpb"] for x in rs]
        tests = [x["test_bpb"] for x in rs]
        acts = [x["active_compute_ratio"] * 100.0 for x in rs]
        tot_mb = rs[0]["size"].get("total_deployed_mb", rs[0]["size"]["packed_size_mb"])
        lines.append(
            f"| **{name}** | {len(rs)} | {tot_mb:.2f} | "
            f"**{np.mean(vals):.4f} ± {np.std(vals, ddof=0):.4f}** | "
            f"**{np.mean(tests):.4f} ± {np.std(tests, ddof=0):.4f}** | "
            f"{np.mean(acts):.1f}% |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet v4 Local Experiment Suite")
    parser.add_argument("--stage", type=str, default="all", choices=["small6_main", "small6_seeds", "base_flagship", "all"])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--base-steps", type=int, default=2000)
    parser.add_argument("--small-bs", type=int, default=32)
    parser.add_argument("--small-ga", type=int, default=2)
    parser.add_argument("--base-bs", type=int, default=16)
    parser.add_argument("--base-ga", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--eval-batches", type=int, default=0, help="0 => full 5MB Val & Test")
    parser.add_argument("--prior-top-k", type=int, default=12)
    parser.add_argument("--prior-k2", type=int, default=8192)
    parser.add_argument("--prior-k3", type=int, default=16384)
    parser.add_argument("--prior-k4", type=int, default=16384)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    splits = load_enwik8_splits(Path("data"), train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    p_a, p_b, p_full = build_or_load_compact_oof_priors(
        splits.train,
        splits.fold_split_idx,
        cache_dir=Path("data/prior_cache"),
        tag="enwik8_90m",
        max_k2=args.prior_k2,
        max_k3=args.prior_k3,
        max_k4=args.prior_k4,
        top_k=args.prior_top_k,
    )
    p_a = p_a.to(device)
    p_b = p_b.to(device)
    p_full = p_full.to(device)
    prior_mb = p_full.deployed_size_mb()

    prior_val = evaluate_prior_only_bpb(splits.val, p_full, batch_size=32, seq_len=512, device=device, max_batches=args.eval_batches)
    prior_test = evaluate_prior_only_bpb(splits.test, p_full, batch_size=32, seq_len=512, device=device, max_batches=args.eval_batches)
    print(f"[prior-v4] Compact Prior ({prior_mb:.2f} MB) | Val BPB={prior_val:.4f} | Test BPB={prior_test:.4f}", flush=True)

    # --- Stage 1: Full 13-variant small6 control & ablation matrix (seed 42) ---
    if args.stage in ("small6_main", "all"):
        out_dir = Path("results/v4_small6_main")
        cfgs = get_v4_configs("small6")
        tcfg = TrainConfig(
            steps=args.steps,
            batch_size=args.small_bs,
            grad_accum=args.small_ga,
            seq_len=512,
            lr=1.5e-3,
            bitlinear_lr_mult=1.25,
            eval_every=args.eval_every,
            eval_batches=args.eval_batches,
            mid_eval_batches=48,
            save_every=500,
            resume=args.resume,
            save_best=True,
            seed=42,
        )
        res_main = []
        for name in SMALL6_MAIN_ORDER:
            r = train_and_evaluate(cfgs[name], tcfg, splits, p_a, p_b, p_full, device, out_dir)
            res_main.append(r)
        write_summary_md(
            res_main, prior_val, prior_test, prior_mb,
            out_dir / "summary.md",
            "EP-BitNet v4 Main Control & Ablation Matrix (small6 ~5.1M, 90 MB enwik8)",
        )
        print(f"\n[STAGE 1 COMPLETE] Summary -> {out_dir / 'summary.md'}", flush=True)

    # --- Stage 2: 3-Seed Significance on 6 Headline Variants (seeds 42, 137, 2026) ---
    if args.stage in ("small6_seeds", "all"):
        out_dir = Path("results/v4_small6_seeds")
        main_dir = Path("results/v4_small6_main")
        cfgs = get_v4_configs("small6")
        seed_results = []
        # Reuse seed 42 from Stage 1 if already completed
        for name in HEADLINE_6:
            s42_path = main_dir / f"{name}.json"
            if s42_path.exists():
                seed_results.append(json.loads(s42_path.read_text(encoding="utf-8")))
            else:
                tcfg = TrainConfig(
                    steps=args.steps, batch_size=args.small_bs, grad_accum=args.small_ga,
                    seq_len=512, lr=1.5e-3, bitlinear_lr_mult=1.25, eval_every=args.eval_every,
                    eval_batches=args.eval_batches, mid_eval_batches=48, save_every=500,
                    resume=args.resume, save_best=False, seed=42,
                )
                seed_results.append(train_and_evaluate(cfgs[name], tcfg, splits, p_a, p_b, p_full, device, out_dir, run_id=f"{name}_s42"))
        for seed in (137, 2026):
            for name in HEADLINE_6:
                tcfg = TrainConfig(
                    steps=args.steps, batch_size=args.small_bs, grad_accum=args.small_ga,
                    seq_len=512, lr=1.5e-3, bitlinear_lr_mult=1.25, eval_every=args.eval_every,
                    eval_batches=args.eval_batches, mid_eval_batches=48, save_every=500,
                    resume=args.resume, save_best=False, seed=seed,
                )
                r = train_and_evaluate(cfgs[name], tcfg, splits, p_a, p_b, p_full, device, out_dir, run_id=f"{name}_s{seed}")
                seed_results.append(r)
        write_seed_summary_md(seed_results, out_dir / "summary_3seeds.md")
        print(f"\n[STAGE 2 COMPLETE] 3-Seed Summary -> {out_dir / 'summary_3seeds.md'}", flush=True)

    # --- Stage 3: 5 Flagship base (~12M) Runs (Total deployed ~4.4 MB for BitNet!) ---
    if args.stage in ("base_flagship", "all"):
        out_dir = Path("results/v4_base_flagship")
        cfgs = get_v4_configs("base")
        tcfg = TrainConfig(
            steps=args.base_steps,
            batch_size=args.base_bs,
            grad_accum=args.base_ga,
            seq_len=512,
            lr=1.5e-3,
            bitlinear_lr_mult=1.25,
            eval_every=args.eval_every,
            eval_batches=args.eval_batches,
            mid_eval_batches=48,
            save_every=500,
            resume=args.resume,
            save_best=True,
            seed=42,
        )
        res_base = []
        for name in BASE_FLAGSHIP_5:
            r = train_and_evaluate(cfgs[name], tcfg, splits, p_a, p_b, p_full, device, out_dir)
            res_base.append(r)
        write_summary_md(
            res_base, prior_val, prior_test, prior_mb,
            out_dir / "summary.md",
            "EP-BitNet v4 Base-Scale (~12M) Flagship Comparison (90 MB enwik8)",
        )
        print(f"\n[STAGE 3 COMPLETE] Base Summary -> {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
