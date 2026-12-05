"""Main CLI runner for EP-BitNet paper-grade experiments (local GPU & Google Colab)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import load_enwik8_splits
from src.model import get_ablation_configs
from src.prior import build_or_load_oof_priors
from src.train import TrainConfig, evaluate_prior_only_bpb, train_and_evaluate


def format_markdown_table(
    results: List[dict],
    prior_only_val_bpb: float,
    prior_only_test_bpb: float,
) -> str:
    # Aggregate multi-seed stats if multiple seeds exist per model name
    by_name = defaultdict(list)
    for r in results:
        by_name[r["name"]].append(r)

    multi_seed = any(len(v) > 1 for v in by_name.values())
    lines = [
        "# EP-BitNet 论文级实验结果（enwik8 字节级建模）",
        "",
        f"- **纯外部统计先验（0 神经参数，0..4-gram Witten-Bell）**：Val BPB = `{prior_only_val_bpb:.4f}` | Test BPB = `{prior_only_test_bpb:.4f}`",
        "",
    ]

    if not multi_seed:
        lines += [
            "| 实验变体 | 总参数量 (M) | 等效权重体积 (MB) | Val BPB ↓ | Test BPB ↓ | 有效算力比 | 推理吞吐 (kB/s) ↑ | 峰值显存 (MB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in results:
            act = r.get("active_compute_ratio", 1.0 / max(r.get("avg_patch_len", 1.0), 1.0))
            lines.append(
                f"| **{r['name']}** | {r['size']['total_params_m']:.2f} | "
                f"{r['size']['packed_size_mb']:.2f} (BF16: {r['size']['bf16_size_mb']:.1f}) | "
                f"**{r['best_val_bpb']:.4f}** | {r['test_bpb']:.4f} | "
                f"{act*100:.1f}% | {r['eval_bytes_per_sec']/1000:.1f} | {r['peak_vram_mb']:.0f} |"
            )
    else:
        lines += [
            "| 实验变体 | 种子数 | 总参数量 (M) | 等效体积 (MB) | Val BPB (mean±std) ↓ | Test BPB (mean±std) ↓ | 有效算力比 | 推理吞吐 (kB/s) ↑ |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, group in by_name.items():
            vals = np.array([g["best_val_bpb"] for g in group], dtype=np.float64)
            tests = np.array([g["test_bpb"] for g in group], dtype=np.float64)
            tputs = np.array([g["eval_bytes_per_sec"] / 1000.0 for g in group], dtype=np.float64)
            act = np.mean([g.get("active_compute_ratio", 1.0) for g in group])
            r0 = group[0]
            lines.append(
                f"| **{name}** | {len(group)} | {r0['size']['total_params_m']:.2f} | "
                f"{r0['size']['packed_size_mb']:.2f} | "
                f"**{vals.mean():.4f} ± {vals.std():.4f}** | "
                f"{tests.mean():.4f} ± {tests.std():.4f} | "
                f"{act*100:.1f}% | {tputs.mean():.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet Paper-Grade Experiment Suite")
    parser.add_argument("--runs", nargs="+", default=None, help="Model variant names to run.")
    parser.add_argument("--scale", type=str, default="base", choices=["small", "base", "large"], help="Model size preset.")
    parser.add_argument("--train-mb", type=int, default=90, help="Training bytes in MB (max 90 for full enwik8).")
    parser.add_argument("--val-mb", type=int, default=5, help="Val split size in MB (standard enwik8 = 5).")
    parser.add_argument("--test-mb", type=int, default=5, help="Test split size in MB (standard enwik8 = 5).")
    parser.add_argument("--steps", type=int, default=3000, help="Optimizer steps per run.")
    parser.add_argument("--batch-size", type=int, default=24, help="Micro batch size.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--seq-len", type=int, default=512, help="Byte sequence length.")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak learning rate.")
    parser.add_argument("--eval-every", type=int, default=500, help="Validation interval in steps.")
    parser.add_argument("--eval-batches", type=int, default=0, help="Eval batches (0 = full val/test split!).")
    parser.add_argument("--save-every", type=int, default=500, help="Checkpoint interval for Colab resume.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted runs and skip completed JSONs.")
    parser.add_argument("--no-save-best", action="store_true", help="Skip saving best model checkpoints.")
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="AMP precision.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on Linux/Colab).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="One or more random seeds.")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data"), help="Directory for enwik8 & prior cache.")
    parser.add_argument("--out-root", type=str, default=str(ROOT / "results"), help="Root output directory (point to Drive on Colab).")
    parser.add_argument("--tag", type=str, default="paper_90m", help="Experiment subdirectory tag.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data_dir = Path(args.data_dir)
    cache_dir = data_dir / "prior_cache"
    out_dir = Path(args.out_root) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_enwik8_splits(
        data_dir,
        train_bytes=args.train_mb * 1_000_000,
        val_bytes=args.val_mb * 1_000_000,
        test_bytes=args.test_mb * 1_000_000,
    )

    prior_for_a, prior_for_b, prior_full = build_or_load_oof_priors(
        splits.train,
        splits.fold_split_idx,
        cache_dir=cache_dir,
        tag=f"enwik8_{args.train_mb}m",
        target_chunk_rate=0.25,
    )
    prior_for_a = prior_for_a.to(device)
    prior_for_b = prior_for_b.to(device)
    prior_full = prior_full.to(device)

    prior_val_bpb = evaluate_prior_only_bpb(
        splits.val, prior_full, args.batch_size, args.seq_len, device, max_batches=args.eval_batches
    )
    prior_test_bpb = evaluate_prior_only_bpb(
        splits.test, prior_full, args.batch_size, args.seq_len, device, max_batches=args.eval_batches
    )
    print(
        f"[prior-only] Zero-param Witten-Bell 0..4-gram ({args.train_mb}MB fit): "
        f"val_bpb={prior_val_bpb:.4f}, test_bpb={prior_test_bpb:.4f}",
        flush=True,
    )

    all_cfgs = get_ablation_configs(scale=args.scale)
    selected_names = args.runs if args.runs is not None else [
        "B0_Transformer",
        "B1_LinearSSM",
        "F0_EPBitNet",
        "V2B_EntropyMoD",
        "V3B_EntropyMoD_NoCrutch",
        "V3C_PriorDropAux_BitNet",
        "V3D_PriorDropAux_BF16",
        "V3E_FlatPriorDropAux_BF16",
    ]
    for name in selected_names:
        if name not in all_cfgs:
            raise ValueError(f"Unknown run '{name}'. Available: {list(all_cfgs.keys())}")

    results = []
    for seed in args.seeds:
        train_cfg = TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=args.lr,
            warmup_steps=max(50, min(300, args.steps // 10)),
            eval_every=args.eval_every,
            eval_batches=args.eval_batches,
            save_every=args.save_every,
            resume=args.resume,
            save_best=(not args.no_save_best),
            seed=seed,
            amp_mode=args.amp,
            use_compile=args.compile,
        )
        for name in selected_names:
            run_id = f"{name}_s{seed}" if len(args.seeds) > 1 else name
            res = train_and_evaluate(
                model_cfg=all_cfgs[name],
                train_cfg=train_cfg,
                splits=splits,
                prior_for_a=prior_for_a,
                prior_for_b=prior_for_b,
                prior_full=prior_full,
                device=device,
                out_dir=out_dir,
                run_id=run_id,
            )
            results.append(res)

    summary_md = format_markdown_table(results, prior_val_bpb, prior_test_bpb)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    with open(out_dir / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "scale": args.scale,
                "train_mb": args.train_mb,
                "val_mb": args.val_mb,
                "test_mb": args.test_mb,
                "prior_only_val_bpb": prior_val_bpb,
                "prior_only_test_bpb": prior_test_bpb,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + summary_md)


if __name__ == "__main__":
    main()
