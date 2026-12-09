"""Generate 300-DPI 4-panel publication figure for EP-BitNet V5 GPU Triton G2 acceptance results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "v5_gpu_triton"


def main() -> None:
    res = json.loads((OUT_DIR / "gpu_triton_acceptance_results.json").read_text(encoding="utf-8"))
    g1_d = res["gate1"]["delta_bench"]
    g1_b = res["gate1"]["bitlinear_bench"]
    g3 = res["gate3"]["configs"]
    g4 = res["gate4"]["throughput"]
    g5 = res["gate5"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.85,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=300)

    # =========================================================================
    # Panel A: Pure Chunkwise Gated Delta Fwd+Bwd Latency & VRAM Scaling
    # =========================================================================
    ax = axes[0, 0]
    d_labels = [r["tag"].replace(" ", "\n") for r in g1_d]
    pt_ms = [r["pytorch_ms"] for r in g1_d]
    tr_ms = [r["triton_ms"] for r in g1_d]
    spds = [r["speedup"] for r in g1_d]
    vrams = [r["vram_saved_pct"] for r in g1_d]

    x = np.arange(len(d_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, pt_ms, width=w, label="PyTorch Chunkwise Delta", color="#7f8c8d", edgecolor="white")
    b2 = ax.bar(x + w / 2, tr_ms, width=w, label="Triton SRAM-Resident Delta (G2)", color="#c0392b", edgecolor="white")

    for i, (r_pt, r_tr, spd, vr) in enumerate(zip(pt_ms, tr_ms, spds, vrams)):
        ax.text(x[i] - w / 2, r_pt + 1.0, f"{r_pt:.1f}ms", ha="center", va="bottom", fontsize=7.6, color="#444444")
        ax.text(
            x[i] + w / 2 + 0.04, r_tr + 1.0,
            f"{r_tr:.1f}ms\n({spd:.1f}x)\n-{vr:.0f}% mem",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#922b21",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(d_labels, fontsize=8.5)
    ax.set_ylabel("Fwd + Bwd Latency (ms, lower is better)")
    ax.set_title("A. Pure Chunkwise Gated Delta Kernel (Fwd + Bwd, RTX 5070)")
    ax.set_ylim(0, max(pt_ms) * 1.24)
    ax.grid(axis="y")
    ax.legend(frameon=True, fontsize=8.2, loc="upper left")

    # =========================================================================
    # Panel B: Pure Real 2-Bit W2A8 INT8 Tensor-Core Speedup vs BF16 cuBLAS
    # =========================================================================
    ax = axes[0, 1]
    pick_keys = [
        ("V5-50M GateUp", 512, "50M GateUp\n1024x4096\nM=512"),
        ("LLM-1B Square", 1, "1B Square\n4096x4096\nM=1"),
        ("LLM-1B Square", 512, "1B Square\n4096x4096\nM=512"),
        ("LLM-7B FFN", 1, "7B FFN\n4096x11008\nM=1"),
        ("LLM-7B FFN", 8, "7B FFN\n4096x11008\nM=8"),
        ("LLM-7B FFN", 64, "7B FFN\n4096x11008\nM=64"),
        ("LLM-7B FFN", 512, "7B FFN\n4096x11008\nM=512"),
    ]
    lookup = {(r["label"], r["M"]): r for r in g1_b}
    b_xlabels, spd_bf16, spd_fake = [], [], []
    for k_lbl, k_m, disp in pick_keys:
        if (k_lbl, k_m) in lookup:
            r = lookup[(k_lbl, k_m)]
            b_xlabels.append(disp)
            spd_bf16.append(r["speedup_vs_bf16"])
            spd_fake.append(r["speedup_vs_fake"])

    xb = np.arange(len(b_xlabels))
    wb = 0.36
    ax.bar(xb - wb / 2, spd_bf16, width=wb, label="Speedup vs BF16 cuBLAS (F.linear)", color="#2980b9", edgecolor="white")
    ax.bar(xb + wb / 2, spd_fake, width=wb, label="Speedup vs PyTorch FakeQuant BitLinear", color="#e67e22", edgecolor="white")
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)
    for i, (sb, sf) in enumerate(zip(spd_bf16, spd_fake)):
        ax.text(xb[i] - wb / 2, sb + 0.12, f"{sb:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1a5276")
        ax.text(xb[i] + wb / 2, sf + 0.12, f"{sf:.2f}x", ha="center", va="bottom", fontsize=7.5, color="#935116")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_xlabels, fontsize=7.8)
    ax.set_ylabel("Speedup Ratio (higher is better)")
    ax.set_title("B. Real 2-Bit Packed W2A8 INT8 Tensor-Core GEMM (0.00 Int Err, 8x Smaller)")
    ax.set_ylim(0, max(max(spd_bf16), max(spd_fake)) * 1.22)
    ax.grid(axis="y")
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    # =========================================================================
    # Panel C: Full End-to-End Training (fwd + bwd + AdamW) Throughput & VRAM
    # =========================================================================
    ax = axes[1, 0]
    c_labels = [
        r["label"].replace("V5_", "").replace(" (", "\n(").replace("   ", "")
        for r in g3
    ]
    pt_tps = [r["pytorch_tok_s"] / 1000.0 for r in g3]
    tr_tps = [r["triton_tok_s"] / 1000.0 for r in g3]
    c_spds = [r["speedup"] for r in g3]
    c_vram = [r["vram_saved_pct"] for r in g3]

    xc = np.arange(len(c_labels))
    wc = 0.36
    ax.bar(xc - wc / 2, pt_tps, width=wc, label="PyTorch Baseline (BF16 AMP)", color="#7f8c8d", edgecolor="white")
    ax.bar(xc + wc / 2, tr_tps, width=wc, label="Triton G2 (Delta + Fused STE + RMSNorm)", color="#27ae60", edgecolor="white")
    for i, (vp, vt, sp, vr) in enumerate(zip(pt_tps, tr_tps, c_spds, c_vram)):
        ax.text(xc[i] - wc / 2, vp + 1.5, f"{vp:.1f}k", ha="center", va="bottom", fontsize=7.5, color="#444444")
        ax.text(
            xc[i] + wc / 2, vt + 1.5,
            f"{vt:.1f}k\n({sp:.2f}x)\n-{vr:.0f}% VRAM",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#196f3d",
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=7.9)
    ax.set_ylabel("Training Throughput (k tok/s, fwd+bwd+AdamW)")
    ax.set_title("C. Full V5-Hippocampus End-to-End Training Throughput & Peak VRAM")
    ax.set_ylim(0, max(tr_tps) * 1.44)
    ax.grid(axis="y")
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")

    # =========================================================================
    # Panel D: Full 12M Autoregressive Streaming & Batched Serving (B=1..128)
    # =========================================================================
    ax = axes[1, 1]
    bs = [r["batch_size"] for r in g4]
    xd = np.arange(len(bs))
    wd = 0.21
    y_eager = [r["eager_fake_bps"] for r in g4]
    y_cg_fake = [r["cg_fake_bps"] for r in g4]
    y_cg_bf16 = [r["cg_bf16_bps"] for r in g4]
    y_cg_w2a8 = [r["cg_w2a8_bps"] for r in g4]

    ax.bar(xd - 1.5 * wd, y_eager, width=wd, label="PyTorch Eager (FakeBit)", color="#95a5a6", edgecolor="white")
    ax.bar(xd - 0.5 * wd, y_cg_fake, width=wd, label="CUDA Graph + FakeBit", color="#e67e22", edgecolor="white")
    ax.bar(xd + 0.5 * wd, y_cg_bf16, width=wd, label="CUDA Graph + BF16 cuBLAS", color="#2980b9", edgecolor="white")
    ax.bar(xd + 1.5 * wd, y_cg_w2a8, width=wd, label="CUDA Graph + Triton W2A8 + FusedDelta", color="#8e44ad", edgecolor="white")

    ax.set_yscale("log")
    for i, r in enumerate(g4):
        v = r["cg_w2a8_bps"]
        lbl = f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}"
        ax.text(
            xd[i] + 1.5 * wd, v * 1.18,
            f"{lbl} B/s\n({r['speedup_vs_cg_bf16']:.2f}x BF16)",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#5b2c6f",
        )
    ax.set_xticks(xd)
    ax.set_xticklabels([f"B={b}" for b in bs], fontsize=8.6)
    ax.set_ylabel("Autoregressive Decode Throughput (Bytes/sec, log)")
    ax.set_title("D. 12M Flagship Streaming & Batched Serving (Real 2-Bit 2.74 MB Weights)")
    ax.set_ylim(20, max(y_cg_w2a8) * 12.0)
    ax.grid(axis="y")
    ax.legend(frameon=True, fontsize=7.5, loc="upper left", ncol=2)

    # Add clean Gate 5 convergence badge in Panel D upper-left clear space below legend
    ax.text(
        0.015, 0.78,
        f"Gate 5 (100-step enwik8 train): {g5['speedup']:.2f}x faster, -{g5['vram_saved_pct']:.1f}% VRAM\n"
        f"Val BPB: PyTorch {g5['pytorch_val_bpb']:.4f} vs Triton {g5['triton_val_bpb']:.4f} (diff={g5['val_bpb_abs_diff']:.4f})",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9f9", edgecolor="#8e44ad", alpha=0.95),
    )

    gpu_name = res["meta"]["gpu_name"]
    fig.suptitle(
        f"EP-BitNet v5-Hippocampus GPU Triton G2 Acceptance Suite — {gpu_name} (sm_120, Triton {res['meta']['triton_version']})",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    png_p = OUT_DIR / "fig_gpu_triton_benchmark.png"
    pdf_p = OUT_DIR / "fig_gpu_triton_benchmark.pdf"
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    print(f"[plot] Saved {png_p} and {pdf_p}")


if __name__ == "__main__":
    main()
