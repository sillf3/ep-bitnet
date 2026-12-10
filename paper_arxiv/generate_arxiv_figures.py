"""Generate publication-grade vector PDF + 300 DPI PNG figures for the EP-BitNet arXiv Technical Report.

Creates/copies all 7 figures into paper_arxiv/figures/:
  - fig1_architecture.pdf/.png      : Clean full-stack EP-BitNet architecture overview diagram
  - fig2_scaling_and_avx512.pdf/.png: Verified 3-scale iso-token scaling law + C++20 AVX-512 cache-residency scaling
  - fig3_gpu_triton.pdf/.png        : Verified GPU Triton G2 4-panel suite (copied from results/v5_gpu_triton)
  - fig4_hard_reasoning.pdf/.png    : Verified Track 1 Hard Reasoning (copied from results/v6_reasoner/figures)
  - fig5_enwik8_v6_depth.pdf/.png   : Verified V6 enwik8 ablations, 12M flagships (exact JSON sizes), & early-exit Pareto
  - fig6_mtp4_and_ood.pdf/.png      : Verified MTP-4 speculative decoding & 5-domain OOD (copied from results/v6_reasoner/figures)
  - fig7_tier2_3l_ac.pdf/.png       : Verified C++20 Tier-2 3L lossless compression (copied from results/v6_reasoner/figures)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _box(ax, x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155",
         title_color="#0F172A", sub_color="#334155", lw=1.3, radius=0.14,
         title_fs=9.0, sub_fs=7.6, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_color, linespacing=1.22, zorder=zorder + 1)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)
    return patch


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.35, rad=0.0, ls="-", zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(13.6, 6.4))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.7)
    ax.axis("off")

    # Title banner
    ax.text(7.0, 6.46, "EP-BitNet Full-Stack Architecture: Complementary Learning Systems, Recurrent Latent Reasoning & Edge Co-Design",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A")

    # --- Column 1: Input & Dual-Scale Nonparametric Hippocampus ---
    # Grouping background for Fast Nonparametric Tier
    bg_hipp = FancyBboxPatch(
        (0.22, 1.38), 3.15, 4.72,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#F0FDFA", edgecolor="#0D9488", linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(bg_hipp)
    ax.text(1.795, 5.95, "Nonparametric Fast Hippocampus", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#0F766E", zorder=2)

    _box(ax, 0.42, 4.92, 2.75, 0.78,
         "Raw Byte Stream (V = 256)",
         "Tokenizer-free x_1..t in {0..255}\nByte Embedding + Causal Signals",
         fc="#FFFFFF", ec="#0F766E", title_fs=8.8, sub_fs=7.4)

    _box(ax, 0.42, 3.68, 2.75, 0.96,
         "Dual-Scale OnlineEpisodicPrior",
         "Tier-1 (W=2KB, 90KB): Orders 0,1,2,3,4,6\nTier-2 (W=64KB): Disjoint 3L/6L + 8L/12L\nZero pretraining, O(1) ring (<2 us/B)",
         fc="#CCFBF1", ec="#0D9488", title_color="#115E59", title_fs=8.5, sub_fs=7.1)

    _box(ax, 0.42, 2.55, 2.75, 0.85,
         "Optional Static Prior (0 or 1.41 MB)",
         "2-fold OOF Witten-Bell 0-4-gram\nOmitted in 3.35 MB ZeroStatic mode",
         fc="#F1F5F9", ec="#64748B", title_fs=8.3, sub_fs=7.1)

    _box(ax, 0.42, 1.54, 2.75, 0.76,
         "Strictly Causal Surprise Features e_t",
         "S_stat, H_stat, S_epi, Exact H_epi, gap\nOOD Shift EMA: tau_t = sig(2.5*(d_t - theta))",
         fc="#FEF3C7", ec="#D97706", title_color="#92400E", title_fs=8.2, sub_fs=7.0)

    _arrow(ax, 1.795, 4.92, 1.795, 4.64, color="#0F766E")
    _arrow(ax, 1.795, 3.68, 1.795, 3.40, color="#64748B", ls=":")
    _arrow(ax, 1.795, 2.55, 1.795, 2.30, color="#D97706")

    # --- Column 2: Slow 1.58-Bit Neocortex + Recurrent Latent Reasoning Loop ---
    bg_neo = FancyBboxPatch(
        (3.62, 1.38), 5.82, 4.72,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.35, zorder=1
    )
    ax.add_patch(bg_neo)
    ax.text(6.53, 5.95, "1.58-Bit Slow Neocortex & Shared-Weight Recurrent Latent Reasoner (R Loops)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1D4ED8", zorder=2)

    # K=4 Birkhoff streams block (leaves clean 0.42-wide left channel for feedback arc)
    _box(ax, 4.18, 4.82, 5.08, 0.86,
         "Surprise-Modulated mHC (K = 4 Birkhoff Residual Streams)",
         "H_res(e_t, x) = Sinkhorn_4(2.5 tanh(logits / 2.5))  [doubly stochastic, sigma_max <= 1.001]\nRead-in h_in = sum alpha_k X_k   |   Write-out X <- H_res X + beta_out * Delta_blk",
         fc="#EDE9FE", ec="#7C3AED", title_color="#5B21B6", title_fs=8.5, sub_fs=7.0)

    # Core Layer Block (x L layers)
    bg_blk = FancyBboxPatch(
        (4.18, 2.66), 5.08, 1.88,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FFFFFF", edgecolor="#2563EB", linewidth=1.25, zorder=2
    )
    ax.add_patch(bg_blk)
    ax.text(6.72, 4.40, "Shared Layer Stack (L = 6/8 Blocks, 100% Weight-Tied Across Loops r = 0..R-1)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E40AF", zorder=3)

    _box(ax, 4.32, 3.44, 2.18, 0.78,
         "EntropyFiLM + ShortConv",
         "Pre-RMSNorm + FiLM(e_t)\nCausal Depthwise Conv (k=4)",
         fc="#DBEAFE", ec="#2563EB", title_fs=8.0, sub_fs=6.8, zorder=3)

    _box(ax, 6.64, 3.44, 2.48, 0.78,
         "Surprise-Gated Delta Mixer",
         "S_t = a_t S_{t-1} + eta_t k_t(v_t - a_t k_t^T S)\nO(1) State (0.70 MB @ 16KB), 1.58b QKV/O",
         fc="#DBEAFE", ec="#1D4ED8", title_fs=8.0, sub_fs=6.6, zorder=3)

    _box(ax, 4.32, 2.77, 4.80, 0.52,
         "Single-Norm 1.58-Bit SwiGLU FFN  (BitLinear: W in {-1, 0, +1}, A in INT8)",
         "Exact-int eval matmul F.linear(x_int, w_tern) * (gamma / scale): 1.14e-7 step parity",
         fc="#E0E7FF", ec="#4338CA", title_color="#312E81", title_fs=7.9, sub_fs=6.8, zorder=3)

    _arrow(ax, 6.50, 3.83, 6.64, 3.83, color="#2563EB", lw=1.2)
    _arrow(ax, 7.88, 3.44, 7.88, 3.29, color="#4338CA", lw=1.2)

    # TopDownFeedbackBridge & Loop Return
    _box(ax, 4.18, 1.54, 3.16, 0.85,
         "Manifold-Preserving TopDownFeedbackBridge",
         "Stream 0: (1 - g_anc) X_0 + g_anc h_anchor\nStream K-1: X_{K-1} + g_fb W_fb RMSNorm(h_top)\nZero extra BitLinear weights; stable R=3 extrap.",
         fc="#FCE7F3", ec="#DB2777", title_color="#9D174D", title_fs=7.9, sub_fs=6.7, zorder=3)

    _box(ax, 7.50, 1.54, 1.76, 0.85,
         "Surprise Early-Exit",
         "Easy bytes exit r=0\nEE(0): 73.7% FLOPs\n67-72% of R=2 gain",
         fc="#FEF9C3", ec="#CA8A04", title_color="#854D0E", title_fs=7.9, sub_fs=6.7, zorder=3)

    # Connecting arrows inside Column 2
    _arrow(ax, 6.72, 4.82, 6.72, 4.54, color="#7C3AED")
    _arrow(ax, 5.76, 2.66, 5.76, 2.39, color="#DB2777")
    _arrow(ax, 8.38, 2.66, 8.38, 2.39, color="#CA8A04")

    # Clean orthogonal-style feedback loop path in dedicated left channel (x=3.86)
    ax.plot([4.18, 3.86, 3.86], [1.96, 1.96, 5.15], color="#DB2777", lw=1.65, zorder=5)
    _arrow(ax, 3.86, 5.15, 4.18, 5.15, color="#DB2777", lw=1.65, zorder=5)
    ax.text(3.86, 3.58, "Loop r -> r+1\n(Per-Loop S^(r))", rotation=90, ha="center", va="center",
            fontsize=7.1, fontweight="bold", color="#9D174D",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFF1F2", ec="#F472B6", lw=0.85), zorder=6)

    # Arrows from Column 1 to Column 2
    _arrow(ax, 3.17, 5.36, 4.18, 5.36, color="#0F766E")
    _arrow(ax, 3.17, 1.78, 4.18, 1.78, color="#D97706", ls="--")

    # --- Column 3: Outputs (OOD Tri-System Fusion + MTP-4 Speculative Generation) ---
    bg_out = FancyBboxPatch(
        (9.78, 1.38), 3.98, 4.72,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#F0FDF4", edgecolor="#16A34A", linewidth=1.2, zorder=1
    )
    ax.add_patch(bg_out)
    ax.text(11.77, 5.95, "Adaptive Output, Coding & Speculation", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#15803D", zorder=2)

    _box(ax, 9.98, 4.55, 3.58, 1.14,
         "Asymmetric OOD Log-Opinion Pool",
         "l_out = (1 - 0.55*tau) log P_neural\n  + lam_stat(1-tau) log P_stat + lam_epi(tau) log P_epi\nAnti-Shadowing (Prior-Drop 0.5 + Aux CE 0.5)\nZeroStatic: Neural-Surprise OOD Gate (S_neu - S_epi)",
         fc="#DCFCE7", ec="#16A34A", title_color="#14532D", title_fs=8.3, sub_fs=6.9)

    _box(ax, 9.98, 3.12, 3.58, 1.15,
         "Sequential Byte-MTP-4 (t+2..t+4)",
         "3 lightweight heads sharing byte_emb & lm_head\nStrippable to 0 MB for pure compression!\nBatched verify_chunk() + O(1) episodic undo:\n2.18x-2.25x GPU / 1.96x CPU lossless speedup",
         fc="#FFFFFF", ec="#059669", title_color="#065F46", title_fs=8.3, sub_fs=6.9)

    _box(ax, 9.98, 1.54, 3.58, 1.28,
         "Dual Real-World Deployment Modes",
         "1) Lossless Arithmetic Coding (32-bit AC):\n   60/60 SHA-256 bit-exact across 5 domains\n   Beats zstd-19 & PPMd on 1KB packets (5/5)\n2) Fast O(1) Byte Autoregressive Generation",
         fc="#ECFDF5", ec="#047857", title_color="#064E3B", title_fs=8.3, sub_fs=6.9)

    _arrow(ax, 9.26, 5.12, 9.98, 5.12, color="#15803D")
    _arrow(ax, 9.26, 3.70, 9.98, 3.70, color="#059669")
    _arrow(ax, 11.77, 4.55, 11.77, 4.27, color="#16A34A", ls=":")
    _arrow(ax, 11.77, 3.12, 11.77, 2.82, color="#047857")

    # --- Bottom Strip: Hardware Co-Design Engines ---
    bg_hw = FancyBboxPatch(
        (0.22, 0.16), 13.54, 0.98,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#1E293B", edgecolor="#0F172A", linewidth=1.3, zorder=2
    )
    ax.add_patch(bg_hw)
    ax.text(7.0, 0.94, "Hardware-Native Full-Stack Execution Backends (Zero-Overhead 2-Bit Packing & SRAM-Resident Recurrence)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#F8FAFC", zorder=3)

    _box(ax, 0.42, 0.27, 6.38, 0.50,
         "CPU Edge Engine: Native C++20 epzip (EPZ2, AVX-512 VNNI)",
         "True 2-bit L3-resident weights: 10.14x vs C++ FP32 (348.5 GOPS, 0.00 int err) | 45 KB/s 16-stream",
         fc="#334155", ec="#38BDF8", title_color="#7DD3FC", sub_color="#E2E8F0",
         lw=1.1, radius=0.09, title_fs=8.1, sub_fs=6.9, zorder=3)

    _box(ax, 7.18, 0.27, 6.38, 0.50,
         "GPU Engine: Triton G2 + Blackwell sm_120 INT8 W2A8 + CUDA Graphs",
         "SRAM Delta 18.5x (-67.6% mem) | W2A8 6.19x vs BF16 (8.0x VRAM) | 3.52x train | 105.6 KB/s B=128",
         fc="#334155", ec="#A78BFA", title_color="#DDD6FE", sub_color="#E2E8F0",
         lw=1.1, radius=0.09, title_fs=8.1, sub_fs=6.9, zorder=3)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_scaling_and_avx512():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # --- Panel A: Exact 3-Scale Iso-Token Scaling Law (98.3M B = 1.09 epochs) ---
    scales = np.array([5.5, 12.0, 28.5])
    bf16_v51 = [1.4310, 1.3721, 1.3308]
    bit_v51 = [1.5156, 1.4355, 1.3807]
    gdn = [1.5299, 1.4312, 1.3763]
    rope = [1.4603, 1.3820]

    ax1.plot(scales, gdn, "r^--", lw=2.0, ms=7.5, label="Gated DeltaNet BF16 (ICLR '25)")
    ax1.plot(scales[:2], rope, "s:", color="#7C3AED", lw=2.0, ms=7.0, label="RoPE Transformer BF16 (O(N) KV)")
    ax1.plot(scales, bit_v51, "*-", color="#059669", lw=2.3, ms=10.5, label="EP-BitNet v5.1 1.58-Bit (O(1))")
    ax1.plot(scales, bf16_v51, "o-", color="#2563EB", lw=2.3, ms=7.5, label="EP-BitNet v5.1 BF16 (O(1))")

    # V6 12M overlays + L=2048 highlights
    ax1.scatter([12.0], [1.4087], marker="D", s=68, color="#10B981", edgecolor="#064E3B", lw=1.0, zorder=6,
                label="V6 ZeroStatic 1.58b (3.35 MB, 0 table)")
    ax1.scatter([12.0], [1.3526], marker="P", s=82, color="#1D4ED8", edgecolor="#0F172A", lw=0.8, zorder=6,
                label="V6 Full BF16 (12M, R=2: 1.3526)")
    ax1.scatter([28.5], [1.2992], marker="X", s=85, color="#0F172A", zorder=6,
                label="28.5M L=2048 Extrap. (BF16: 1.2992)")
    ax1.scatter([28.5], [1.3487], marker="P", s=78, color="#047857", zorder=6,
                label="28.5M L=2048 Extrap. (BitNet: 1.3487)")

    # Clean non-overlapping annotations
    ax1.annotate("1.5156\n(2.94 MB)", xy=(5.5, 1.5156), xytext=(4.35, 1.505),
                 fontsize=7.7, fontweight="bold", color="#047857", ha="center")
    ax1.annotate("1.4310", xy=(5.5, 1.4310), xytext=(4.55, 1.425),
                 fontsize=7.8, fontweight="bold", color="#1D4ED8", ha="center")
    ax1.annotate("V6 ZeroSt.\n1.4087 (3.35 MB)", xy=(12.0, 1.4087), xytext=(15.5, 1.424),
                 fontsize=7.5, fontweight="bold", color="#047857",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9))
    ax1.annotate("V6 R=2: 1.3526", xy=(12.0, 1.3526), xytext=(7.2, 1.335),
                 fontsize=7.7, fontweight="bold", color="#1D4ED8",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9))
    ax1.annotate("1.3807 (7.97 MB)", xy=(28.5, 1.3807), xytext=(24.5, 1.404),
                 fontsize=7.6, fontweight="bold", color="#047857", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=0.85))
    ax1.annotate("1.3308", xy=(28.5, 1.3308), xytext=(23.8, 1.325),
                 fontsize=7.8, fontweight="bold", color="#1D4ED8", ha="center")
    ax1.annotate("1.2992 (L=2048)", xy=(28.5, 1.2992), xytext=(20.8, 1.296),
                 fontsize=7.7, fontweight="bold", color="#0F172A", ha="center")

    # Gap arrows (-41% shrinking 1.58-bit gap)
    ax1.annotate("", xy=(5.72, 1.513), xytext=(5.72, 1.433),
                 arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.1))
    ax1.text(5.95, 1.474, "+0.085", fontsize=7.6, fontweight="bold", color="#334155")

    ax1.annotate("", xy=(29.8, 1.380), xytext=(29.8, 1.331),
                 arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.1))
    ax1.text(30.6, 1.355, "+0.050\n(-41%!)", fontsize=7.6, fontweight="bold", color="#0F172A", va="center")

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.xaxis.set_minor_locator(plt.NullLocator())
    ax1.set_xticks([5.5, 12.0, 28.5])
    ax1.set_xticklabels(["5.5M\n(small6)", "12M\n(base)", "28.5M\n(large)"])
    ax1.set_xlim(3.8, 41.0)
    ax1.set_ylim(1.280, 1.555)
    ax1.set_xlabel("Model Parameters (Log Scale, Iso-Token = 98.3M Bytes = 1.09 Epochs)")
    ax1.set_ylabel("Full 5 MB enwik8 Test BPB (Lower is Better)")
    ax1.set_title("(a) Iso-Token Scaling Law & Shrinking 1.58-Bit Gap")
    ax1.grid(True, alpha=0.28, linestyle="--")
    ax1.legend(loc="upper right", fontsize=7.1, framealpha=0.92)

    # --- Panel B: Native C++20 EPZ2 AVX-512 Cache-Residency Scaling Law ---
    labels = ["5.5M\n(3.74 MB)", "12M ZeroSt.\n(4.35 MB)", "12M Base\n(5.81 MB)", "28.5M Large\n(10.67 MB)"]
    fp32_bps = [3182, 967, 988, 319]
    vnni_bps = [5441, 5137, 5079, 3233]
    speedups = ["1.71x", "5.31x", "5.14x", "10.14x"]
    s16 = ["35.2k", "45.0k", "45.0k", "27.2k"]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, fp32_bps, w, color="#94A3B8", label="C++ AVX-512 FP32 FMA (1-Core)")
    ax2.bar(x + w / 2, vnni_bps, w, color="#059669", label="C++ 2-Bit AVX-512 VNNI (1-Core)")

    for i in range(len(labels)):
        ax2.text(x[i] - w / 2, fp32_bps[i] + 100, f"{fp32_bps[i]:,}", ha="center", va="bottom",
                 fontsize=7.5, color="#475569")
        ax2.text(x[i] + w / 2, vnni_bps[i] + 110,
                 f"{speedups[i]}\n({vnni_bps[i]:,} B/s)\n16-str: {s16[i]}",
                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#065F46", linespacing=1.18)

    ax2.annotate("FP32 (114 MB) spills L3 -> DRAM;\n2-bit (6.6 MB) stays 100% L3-resident!",
                 xy=(3 - w / 2, 540), xytext=(1.42, 2450),
                 fontsize=7.8, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2, connectionstyle="arc3,rad=0.18"))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 6900)
    ax2.set_ylabel("End-to-End Streaming Compression Speed (Bytes/sec)")
    ax2.set_title("(b) Native C++20 EPZ2 AVX-512 Scaling Law (AMD Zen 5)")
    ax2.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig2_scaling_and_avx512.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_scaling_and_avx512.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_enwik8_v6_depth():
    p3 = json.loads((ROOT / "results/v6_reasoner/part3_base12m/part3_summary.json").read_text(encoding="utf-8"))
    ee = p3["depth_and_early_exit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # --- Panel A: Exact JSON sizes & Test BPB ---
    items = [
        ("5.5M Ext GatedDeltaNet (10.2MB)", 1.5299, "#64748B"),
        ("5.5M V5.1 BitNet (2.94MB)", 1.5156, "#94A3B8"),
        ("5.5M V6 Full BitNet (3.13MB*)", 1.5023, "#16A34A"),
        ("5.5M V5.1 BF16 (11.9MB)", 1.4310, "#475569"),
        ("5.5M V6 +mHC (11.9MB)", 1.4235, "#7C3AED"),
        ("5.5M V6 +mHC+LoopR2 (12.1MB)", 1.4176, "#0D9488"),
        ("12M Ext GatedDeltaNet (22.4MB)", 1.4312, "#64748B"),
        ("12M V5.1 ZeroStatic (2.98MB)", 1.4343, "#94A3B8"),
        ("12M V6 Full BitNet (4.79MB*)", 1.4136, "#15803D"),
        ("12M V6 ZeroStatic (3.35MB*)", 1.4087, "#10B981"),
        ("12M Ext RoPE TF (21.9MB)", 1.3820, "#EA580C"),
        ("12M V5.1 BF16 (24.2MB)", 1.3721, "#475569"),
        ("12M V6 Full BF16 (L=1024)", 1.3526, "#2563EB"),
        ("12M V6 Full BF16 (L=2048)", 1.3203, "#1D4ED8"),
    ]
    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    y = np.arange(len(items))

    ax1.barh(y, vals, color=cols, height=0.68, edgecolor="none")
    ax1.invert_yaxis()
    ax1.axhline(5.5, color="#CBD5E1", lw=1.1, ls="-")
    for i, v in enumerate(vals):
        ax1.text(v + 0.004, i, f"{v:.4f}", va="center", ha="left", fontsize=7.7,
                 fontweight="bold" if ("V6" in labels[i]) else "normal", color="#0F172A")
    ax1.text(1.568, 5.25, "*stripped size (excl. MTP)", ha="right", va="bottom",
             fontsize=7.3, style="italic", color="#475569")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.set_xlim(1.28, 1.575)
    ax1.set_xlabel("Full 5 MB enwik8 Test BPB (Lower is Better)")
    ax1.set_title("(a) Iso-Token (98.3M B) V6 Ablations & 12M Flagships")
    ax1.grid(True, axis="x", alpha=0.28, linestyle="--")

    # --- Panel B: Test-Time Adaptive Compute (Early-Exit Pareto) ---
    def _curve(key):
        d = ee[key]
        pts = [(50.0, d["depth_sweep_L1024"]["R1"])]
        for tk in ["thr_+0.8", "thr_+0.4", "thr_+0.0", "thr_-0.5"]:
            pts.append((d["early_exit_sweep_L1024"][tk]["active_compute_ratio"] * 100.0,
                        d["early_exit_sweep_L1024"][tk]["bpb"]))
        pts.append((100.0, d["depth_sweep_L1024"]["R2"]))
        return [p[0] for p in pts], [p[1] for p in pts]

    x_bf, y_bf = _curve("V6_Full_BF16")
    x_bn, y_bn = _curve("V6_Full_BitNet")
    x_zs, y_zs = _curve("V6_ZeroStatic_BitNet")

    ax2.plot(x_bf, y_bf, "o-", color="#2563EB", lw=2.2, ms=6.2, label="12M V6 Full BF16 (24.54 MB*)")
    ax2.plot(x_zs, y_zs, "s-", color="#059669", lw=2.2, ms=6.2, label="12M V6 ZeroStatic 1.58b (3.35 MB*)")
    ax2.plot(x_bn, y_bn, "^-", color="#7C3AED", lw=2.2, ms=6.5, label="12M V6 Full 1.58b (4.79 MB*)")

    ax2.axhline(1.4343, color="#059669", ls=":", lw=1.2, alpha=0.8)
    ax2.text(99.5, 1.4355, "V5.1 ZeroStatic (1.4343)", ha="right", va="bottom", fontsize=7.6, color="#059669")
    ax2.axhline(1.3721, color="#2563EB", ls=":", lw=1.2, alpha=0.8)
    ax2.text(99.5, 1.3733, "V5.1 12M BF16 (1.3721)", ha="right", va="bottom", fontsize=7.6, color="#2563EB")

    ax2.text(50.8, 1.441, "1.4400", fontsize=7.7, fontweight="bold", color="#7C3AED")
    ax2.text(50.8, 1.425, "1.4296", fontsize=7.7, fontweight="bold", color="#059669")
    ax2.text(99.2, 1.4165, "1.4136", ha="right", fontsize=7.7, fontweight="bold", color="#7C3AED")
    ax2.text(99.2, 1.4025, "1.4087", ha="right", fontsize=7.7, fontweight="bold", color="#059669")
    ax2.text(50.8, 1.375, "1.3731", fontsize=7.7, fontweight="bold", color="#2563EB")
    ax2.text(99.2, 1.3475, "1.3526", ha="right", fontsize=7.7, fontweight="bold", color="#2563EB")

    ax2.annotate("EE(0.0): 1.3595\n@ 73.7% FLOPs", xy=(73.7, 1.3595), xytext=(69.0, 1.3485),
                 fontsize=7.6, fontweight="bold", color="#1D4ED8", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0))

    ax2.set_xlim(47, 103)
    ax2.set_ylim(1.343, 1.450)
    ax2.set_xlabel("Active Backbone FLOPs (% of Full R=2 Pass)")
    ax2.set_ylabel("Full 5 MB enwik8 Test BPB (L=1024)")
    ax2.set_title("(b) Test-Time Adaptive Compute: Surprise-Gated Early-Exit")
    ax2.grid(True, alpha=0.28, linestyle="--")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=7.7, framealpha=0.94)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig5_enwik8_v6_depth.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig5_enwik8_v6_depth.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def copy_verified_figures():
    copies = [
        (ROOT / "results/v5_gpu_triton/fig_gpu_triton_benchmark", OUT_DIR / "fig3_gpu_triton"),
        (ROOT / "results/v6_reasoner/figures/fig1_v6_hard_reasoning", OUT_DIR / "fig4_hard_reasoning"),
        (ROOT / "results/v6_reasoner/figures/fig3_v6_mtp4_speculative_and_ood", OUT_DIR / "fig6_mtp4_and_ood"),
        (ROOT / "results/v6_reasoner/figures/fig4_v6_tier2_3l_chinese_ac", OUT_DIR / "fig7_tier2_3l_ac"),
    ]
    for src_stem, dst_stem in copies:
        for ext in (".pdf", ".png"):
            src = Path(str(src_stem) + ext)
            dst = Path(str(dst_stem) + ext)
            assert src.exists(), f"Missing source figure: {src}"
            shutil.copy2(src, dst)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_scaling_and_avx512()
    make_fig5_enwik8_v6_depth()
    copy_verified_figures()
    print("Generated all 7 figures in:", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*.pdf")):
        print(f"  {p.name:32s} {p.stat().st_size / 1024:6.1f} KB")
