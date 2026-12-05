"""Merge V1, V2, and V3 ablation results into a single unified 15-run Markdown leaderboard."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    v1 = json.load(open(ROOT / "results/ablation_v1/all_results.json", encoding="utf-8"))
    v2 = json.load(open(ROOT / "results/ablation_v2/all_results.json", encoding="utf-8"))
    v3 = json.load(open(ROOT / "results/ablation_v3/all_results.json", encoding="utf-8"))
    all_runs = v1["results"] + v2["results"] + v3["results"]

    groups = {
        "B0_Transformer": "基线",
        "B1_LinearSSM": "基线",
        "F0_EPBitNet": "V1 融合",
        "A1_wo_Prior": "V1 消融",
        "A2_wo_EntropyFiLM": "V1 消融",
        "A3_FixedChunk": "V1 消融",
        "A4_wo_BitLinear": "V1 消融",
        "V2A_FlatEPBitNet": "V2 融合",
        "V2B_EntropyMoD": "V2 融合",
        "V2C_FlatEP_BF16": "V2 对照",
        "V2D_EntropyMoD_BF16": "V2 对照",
        "V3A_NoCrutch_BitNet": "V3 消融",
        "V3B_EntropyMoD_NoCrutch": "V3 消融",
        "V3C_PriorDropAux_BitNet": "V3 终极(1.58b)",
        "V3D_PriorDropAux_BF16": "V3 终极(BF16)",
    }

    lines = [
        "# EP-BitNet V1 + V2 + V3 完整 15 组架构演化与消融实验总表（enwik8，16MB，800 步）",
        "",
        f"- **纯外部统计先验（0 神经参数，0..4-gram Witten-Bell）**："
        f"Val BPB = `{v1['prior_only_val_bpb']:.4f}` ｜ Test BPB = `{v1['prior_only_test_bpb']:.4f}`",
        "",
        "| 组别 | 模型变体 | 参数 (M) | 等效体积 (MB) | Val BPB ↓ | Test BPB ↓ | 有效算力比 | 推理吞吐 (kB/s) ↑ | 峰值显存 (MB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in all_runs:
        act = r.get("active_compute_ratio", 1.0 / max(r.get("avg_patch_len", 1.0), 1.0))
        lines.append(
            f"| {groups.get(r['name'], '')} | **{r['name']}** | {r['size']['total_params_m']:.2f} | "
            f"{r['size']['packed_size_mb']:.2f} | **{r['best_val_bpb']:.4f}** | {r['test_bpb']:.4f} | "
            f"{act*100:.1f}% | {r['eval_bytes_per_sec']/1000:.1f} | {r['peak_vram_mb']:.0f} |"
        )

    out_md = ROOT / "results/merged_all_15_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}")
    for r in v3["results"]:
        print(
            f"{r['name']:24s} | val={r['best_val_bpb']:.4f} | test={r['test_bpb']:.4f} | "
            f"gate={r['prior_gate_mean']:.3f} | time={r['total_train_time_s']:.1f}s | "
            f"sample={r['sample_text'][:85]!r}"
        )


if __name__ == "__main__":
    main()
