"""Generate 4 Publication-Grade Vector Figures (PNG + PDF) for EP-BitNet v5.1-Scaling.

Figures saved in `results/v51_scaling/figures/`:
  1. fig1_v51_scaling_law.{png,pdf}          : Iso-token 5.5M->12M->28.5M Scaling Law, shrinking 1.58-bit gap,
                                               convergence curves, and h_epi fix ablation inset.
  2. fig2_v51_public_ood_zerostatic.{png,pdf}: 5-Domain authentic public OOD BPB (L=2048) + ZeroStatic Neural OOD Gate toggle.
  3. fig3_v51_dualscale_multiscale_ac.{png,pdf}: Multi-scale (1KB -> 8KB -> 64KB -> 256KB) SHA-256 bit-exact AC
                                               across all 5 public domains (Short-Only vs Dual-Scale 64KB vs PPMd/zstd).
  4. fig4_v51_edge_pareto_and_avx512.{png,pdf}: Total Deployed Size vs BPB Pareto + C++20 EPZ2 AVX-512 speedup law.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
V51_DIR = ROOT / "results" / "v51_scaling"
FIG_DIR = V51_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#d0d7de",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PALETTE = {
    "v51_bf16": "#1d4ed8",     # Royal Blue
    "v51_bitnet": "#059669",   # Emerald
    "zerostatic": "#0d9488",   # Teal
    "gdn": "#dc2626",          # Crimson
    "rope": "#7c3aed",         # Violet
    "short": "#ea580c",        # Orange
    "ppmd8": "#334155",        # Slate Dark
    "zstd": "#64748b",         # Slate Mid
    "zstd_d": "#94a3b8",       # Slate Light
    "fp32": "#9ca3af",
}


def load_all() -> dict:
    return {
        "p1": json.loads((V51_DIR / "part1_small6" / "part1_summary.json").read_text(encoding="utf-8")),
        "p2": json.loads((V51_DIR / "part2_base12m" / "part2_summary.json").read_text(encoding="utf-8")),
        "p3": json.loads((V51_DIR / "part3_large29m" / "part3_summary.json").read_text(encoding="utf-8")),
        "p4": json.loads((V51_DIR / "part4_eval_ac" / "part4_summary.json").read_text(encoding="utf-8")),
    }


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {FIG_DIR / stem}.{{png,pdf}}")


def plot_fig1_scaling_law(data: dict) -> None:
    p1, p2, p3, p4 = data["p1"], data["p2"], data["p3"], data["p4"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Iso-Token Scaling Law (5.5M -> 12M -> 28.5M) ---
    xs_bf16 = [p1["V51_Hipp_BF16"]["size"]["total_params_m"],
               p2["V51_Hipp_BF16"]["size"]["total_params_m"],
               p3["V51_Hipp_BF16"]["size"]["total_params_m"]]
    ys_bf16 = [p1["V51_Hipp_BF16"]["test_bpb"],
               p2["V51_Hipp_BF16"]["test_bpb"],
               p3["V51_Hipp_BF16"]["test_bpb"]]

    xs_bit = [p1["V51_Hipp_BitNet"]["size"]["total_params_m"],
              p2["V51_Hipp_BitNet"]["size"]["total_params_m"],
              p3["V51_Hipp_BitNet"]["size"]["total_params_m"]]
    ys_bit = [p1["V51_Hipp_BitNet"]["test_bpb"],
              p2["V51_Hipp_BitNet"]["test_bpb"],
              p3["V51_Hipp_BitNet"]["test_bpb"]]

    xs_gdn = [p1["Ext_GatedDeltaNet_BF16"]["size"]["total_params_m"],
              p2["Ext_GatedDeltaNet_BF16"]["size"]["total_params_m"],
              p3["Ext_GatedDeltaNet_BF16"]["size"]["total_params_m"]]
    ys_gdn = [p1["Ext_GatedDeltaNet_BF16"]["test_bpb"],
              p2["Ext_GatedDeltaNet_BF16"]["test_bpb"],
              p3["Ext_GatedDeltaNet_BF16"]["test_bpb"]]

    xs_rope = [p1["Ext_RoPE_Transformer_BF16"]["size"]["total_params_m"],
               p2["Ext_RoPE_Transformer_BF16"]["size"]["total_params_m"]]
    ys_rope = [p1["Ext_RoPE_Transformer_BF16"]["test_bpb"],
               p2["Ext_RoPE_Transformer_BF16"]["test_bpb"]]

    ax1.plot(xs_gdn, ys_gdn, "--^", color=PALETTE["gdn"], lw=2.1, ms=7.5, label="Gated DeltaNet BF16 (ICLR '25)")
    ax1.plot(xs_rope, ys_rope, ":s", color=PALETTE["rope"], lw=2.1, ms=7.0, label="RoPE Transformer BF16 (O(N) KV)")
    ax1.plot(xs_bit, ys_bit, "-*", color=PALETTE["v51_bitnet"], lw=2.6, ms=11, label="EP-BitNet v5.1 1.58-bit (O(1) State)")
    ax1.plot(xs_bf16, ys_bf16, "-o", color=PALETTE["v51_bf16"], lw=2.6, ms=8.0, label="EP-BitNet v5.1 BF16 (O(1) State)")

    # ZeroStatic 2.98 MB star & L=2048 extrapolation stars
    zs_x = p2["V51_ZeroStatic_BitNet"]["size"]["total_params_m"]
    zs_y = p2["V51_ZeroStatic_BitNet"]["test_bpb"]
    ax1.scatter([zs_x], [zs_y], marker="D", s=70, color=PALETTE["zerostatic"], zorder=6,
                label="V5.1 ZeroStatic 1.58-bit (2.98 MB, 0 MB table)")

    t2048 = p4["enwik8_full5mb_L2048"]
    ax1.scatter([xs_bf16[2]], [t2048["large_V51_Hipp_BF16"]], marker="P", s=95, color="#0f172a", zorder=7,
                label=f"L=2048 Extrap (28.5M BF16: {t2048['large_V51_Hipp_BF16']:.4f})")
    ax1.scatter([xs_bit[2]], [t2048["large_V51_Hipp_BitNet"]], marker="P", s=85, color="#047857", zorder=7,
                label=f"L=2048 Extrap (7.97 MB BitNet: {t2048['large_V51_Hipp_BitNet']:.4f})")

    # Annotate shrinking 1.58-bit quantization gap!
    for x, yb, yf, tag in zip(xs_bit, ys_bit, ys_bf16, ["+0.085", "+0.063", "+0.050 (-41%!)"]):
        ax1.annotate("", xy=(x * 1.03, yf), xytext=(x * 1.03, yb),
                     arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.2))
        ax1.text(x * 1.06, 0.5 * (yb + yf), f"Δ={tag}", fontsize=8.5, va="center", color="#1e293b", fontweight="bold")

    # Value labels on V5.1 curves
    for x, y in zip(xs_bf16, ys_bf16):
        ax1.text(x * 0.96, y - 0.011, f"{y:.4f}", fontsize=8.5, ha="right", color=PALETTE["v51_bf16"], fontweight="bold")
    for x, y, mb in zip(xs_bit, ys_bit, ["2.94MB", "4.41MB", "7.97MB"]):
        ax1.text(x * 0.96, y + 0.008, f"{y:.4f}\n({mb})", fontsize=8.0, ha="right", color=PALETTE["v51_bitnet"], fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xticks([5.5, 12, 28.5])
    ax1.set_xticklabels(["5.5M\n(small6)", "12M\n(base)", "28.5M\n(large)"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(4.0, 46.0)
    ax1.set_ylim(1.275, 1.565)
    ax1.set_xlabel("Model Parameters (Log Scale, Iso-Token = 98.3M Bytes = 1.09 Epochs)")
    ax1.set_ylabel("Full 5 MB enwik8 Test BPB (Lower is Better)")
    ax1.set_title("A. Iso-Token Scaling Law & Shrinking 1.58-Bit Gap")
    ax1.legend(loc="upper right", fontsize=8.0)

    # --- Panel B: Training Convergence Curves + h_epi Fix Inset ---
    curves = [
        ("large V5.1 BF16 (28.5M)",    p3["V51_Hipp_BF16"],         PALETTE["v51_bf16"],   "-",  2.4),
        ("large V5.1 BitNet (7.97 MB)",p3["V51_Hipp_BitNet"],       PALETTE["v51_bitnet"], "-",  2.4),
        ("large GatedDeltaNet (53.7M)",p3["Ext_GatedDeltaNet_BF16"],PALETTE["gdn"],        "--", 2.0),
        ("base V5.1 BF16 (12M)",       p2["V51_Hipp_BF16"],         "#60a5fa",             "-.", 1.8),
        ("base RoPE Transf. (21.9M)",  p2["Ext_RoPE_Transformer_BF16"], PALETTE["rope"],   ":",  1.8),
        ("base ZeroStatic (2.98 MB)",  p2["V51_ZeroStatic_BitNet"], PALETTE["zerostatic"], "-.", 1.8),
    ]
    for lbl, rec, col, ls, lw in curves:
        hist = [h for h in rec["history"] if h["step"] >= 500]
        xs_mb = [h["step"] * 32768 / 1e6 for h in hist]
        ys_v = [h["val_bpb"] for h in hist]
        ax2.plot(xs_mb, ys_v, linestyle=ls, color=col, lw=lw, marker="o", ms=4.5, label=lbl)

    ax2.set_xlabel("Training Bytes Seen (MB, L=1024, Triton G2 BF16 AMP)")
    ax2.set_ylabel("Validation BPB (Fixed 32-Batch Subset)")
    ax2.set_title("B. Full-Epoch Convergence Trajectories (RTX 5070)")
    ax2.set_ylim(1.29, 1.98)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Clean inset for single-variable h_epi Shannon entropy fix ablation (empty mid-right whitespace below legend)
    ins = ax2.inset_axes([0.58, 0.44, 0.36, 0.24])
    ins.set_facecolor("white")
    h_leg = p1["V51_Abl_HepiLegacy_BF16"]["test_bpb"]
    h_fix = p1["V51_Abl_HepiFixed_BF16"]["test_bpb"]
    bars = ins.bar([0, 1], [h_leg, h_fix], color=["#94a3b8", PALETTE["v51_bf16"]], width=0.52)
    ins.set_xticks([0, 1])
    ins.set_xticklabels(["Legacy\n(h_epi=0)", "V5.1 Fixed\n(Exact H)"], fontsize=7.5)
    ins.set_ylim(min(h_leg, h_fix) - 0.015, max(h_leg, h_fix) + 0.012)
    ins.set_title(f"h_epi Fix (5.5M): {h_fix - h_leg:+.4f}", fontsize=8.0, fontweight="bold")
    ins.tick_params(axis="y", labelsize=7.5)
    for b, val in zip(bars, [h_leg, h_fix]):
        ins.text(b.get_x() + b.get_width() / 2, val + 0.0015, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig1_v51_scaling_law")


def plot_fig2_public_ood(data: dict) -> None:
    ood = data["p4"]["ood_bpb_L2048"]
    domains = ["enwik8_test", "cpython_stdlib", "pg19_literature", "schemastore_json", "chinese_utf8_lit"]
    dom_labels = ["enwik8 Test\n(In-Domain)", "CPython\nStdlib", "PG-19\nLiterature", "SchemaStore\nJSON", "Chinese Lit.\n(PG UTF-8)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    models = [
        ("base_Ext_RoPE_Transformer_BF16", "12M RoPE Transf. (21.9 MB)", PALETTE["rope"]),
        ("large_Ext_GatedDeltaNet_BF16",   "28.5M GatedDeltaNet (53.7 MB)", PALETTE["gdn"]),
        ("base_V51_ZeroStatic_BitNet",     "12M ZeroStatic 1.58b (2.98 MB!)", PALETTE["zerostatic"]),
        ("large_V51_Hipp_BitNet",          "28.5M V5.1 1.58b (7.97 MB)", PALETTE["v51_bitnet"]),
        ("large_V51_Hipp_BF16",            "28.5M V5.1 BF16 (55.7 MB)", PALETTE["v51_bf16"]),
    ]
    x = np.arange(len(domains))
    w = 0.16
    for idx, (mkey, lbl, col) in enumerate(models):
        vals = [ood[mkey][d]["bpb"] for d in domains]
        offset = (idx - (len(models) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        if mkey in ("base_V51_ZeroStatic_BitNet", "large_V51_Hipp_BitNet"):
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=7.2, rotation=90, color=col, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels, fontsize=9.5)
    ax1.set_ylabel("BPB at L=2048 over 256 KB / Domain (Lower is Better)")
    ax1.set_ylim(0, 5.85)
    ax1.set_title("A. Zero-Fine-Tune OOD Generalization (5 Authentic Public Corpora)")
    ax1.legend(loc="upper left", fontsize=8.2)

    # --- Panel B: ZeroStatic Neural-Surprise OOD Gate Toggle (2.98 MB, 0 MB Static Table!) ---
    v_off = [ood["base_V51_ZeroStatic_NoOODGate"][d]["bpb"] for d in domains]
    v_on = [ood["base_V51_ZeroStatic_BitNet"][d]["bpb"] for d in domains]
    taus = [ood["base_V51_ZeroStatic_BitNet"][d]["ood_tau"] for d in domains]

    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, v_off, width=w2, color="#94a3b8", label="ZeroStatic OOD Gate OFF")
    b2 = ax2.bar(x + w2 / 2, v_on, width=w2, color=PALETTE["zerostatic"], label="ZeroStatic Neural OOD Gate ON (S_neural - S_epi)")

    for i, (vo, vn, tau) in enumerate(zip(v_off, v_on, taus)):
        delta = vn - vo
        top = max(vo, vn)
        col = "#059669" if delta <= 0 else "#dc2626"
        ax2.text(i, top + 0.08, f"{delta:+.3f}\n(τ={tau:.2f})", ha="center", va="bottom", fontsize=8.2, color=col, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["enwik8", "CPython", "PG-19", "JSON", "Chinese"], fontsize=9.5)
    ax2.set_ylabel("BPB (2.98 MB Total Deployed, 0 MB Static Table)")
    ax2.set_ylim(0, 5.0)
    ax2.set_title("B. ZeroStatic Neural-Surprise OOD Gate Ablation")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig2_v51_public_ood_zerostatic")


def plot_fig3_multiscale_ac(data: dict) -> None:
    ms = data["p4"]["multiscale_ac"]
    sizes_k = ["1KB", "8KB", "64KB", "256KB"]
    xs = [1, 8, 64, 256]
    domains = ["enwik8_test", "cpython_stdlib", "pg19_literature", "schemastore_json", "chinese_utf8_lit"]
    titles = [
        "enwik8 Test (Wikipedia XML)",
        "CPython Stdlib (Real Python)",
        "PG-19 Literature (Austen)",
        "SchemaStore JSON (tsconfig)",
        "Chinese Literature (PG UTF-8)",
        "5-Domain Macro Average",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), sharex=True)
    axes_flat = axes.ravel()

    series_spec = [
        ("zstd -19 (Cold)",        PALETTE["zstd"],       ":o",  1.8, lambda r: r["external"]["zstd_19_cold"]["bpb"]),
        ("zstd -19 (+1.4M Dict)",  PALETTE["zstd_d"],     "--s", 1.7, lambda r: r["external"]["zstd_19_dict1p4m"]["bpb"]),
        ("7-Zip PPMd-8 (Packed)",  PALETTE["ppmd8"],      "-^",  2.0, lambda r: r["external"]["ppmd_o8"]["packed_bpb"]),
        ("V5.1 12M Short (W=2KB)", PALETTE["short"],      "--d", 2.0, lambda r: r["epzip"]["V51_Base12M_ShortOnly"]["bpb"]),
        ("V5.1 12M Dual (64KB)",   PALETTE["v51_bf16"],   "-o",  2.3, lambda r: r["epzip"]["V51_Base12M_DualScale"]["bpb"]),
        ("V5.1 ZeroStatic (2.98M)",PALETTE["zerostatic"], "-.v", 1.9, lambda r: r["epzip"]["V51_ZeroStatic12M_Dual"]["bpb"]),
        ("V5.1 29M Dual (7.97M)",  PALETTE["v51_bitnet"], "-*",  2.6, lambda r: r["epzip"]["V51_Large29M_DualScale"]["bpb"]),
    ]

    for idx, ax in enumerate(axes_flat):
        if idx < 5:
            dom = domains[idx]
            for lbl, col, fmt, lw, fn in series_spec:
                ys = [fn(ms[sk][dom]) for sk in sizes_k]
                ax.plot(xs, ys, fmt, color=col, lw=lw, ms=6.2 if "*" not in fmt else 8.5, label=lbl)
            # Annotate Dual-Scale gain at 256KB on JSON and Python cleanly in empty whitespace
            if dom in ("schemastore_json", "cpython_stdlib"):
                y_sh = ms["256KB"][dom]["epzip"]["V51_Base12M_ShortOnly"]["bpb"]
                y_ds = ms["256KB"][dom]["epzip"]["V51_Base12M_DualScale"]["bpb"]
                xy_txt = (24, 2.75) if dom == "cpython_stdlib" else (32, 1.92)
                ax.annotate(f"Dual-Scale 64KB:\n{y_ds - y_sh:+.2f} BPB!", xy=(256, y_ds), xytext=xy_txt,
                            arrowprops=dict(arrowstyle="->", color=PALETTE["v51_bf16"], lw=1.4),
                            fontsize=8.2, fontweight="bold", color=PALETTE["v51_bf16"],
                            bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec=PALETTE["v51_bf16"], lw=0.8))
        else:
            # Panel 6: Macro average across all 5 domains
            for lbl, col, fmt, lw, fn in series_spec:
                ys = [float(np.mean([fn(ms[sk][d]) for d in domains])) for sk in sizes_k]
                ax.plot(xs, ys, fmt, color=col, lw=lw, ms=6.2 if "*" not in fmt else 8.5, label=lbl)

        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(sizes_k)
        ax.set_title(titles[idx], fontsize=11)
        if idx % 3 == 0:
            ax.set_ylabel("True SHA-256 Bit-Exact BPB")
        if idx >= 3:
            ax.set_xlabel("File / Stream Size (Log Scale)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9.0, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Multi-Scale SHA-256 Bit-Exact Lossless Compression: Short-Only vs Dual-Scale 64KB vs PPMd & zstd",
                 fontsize=13, fontweight="bold", y=1.08)
    fig.tight_layout()
    save_fig(fig, "fig3_v51_dualscale_multiscale_ac")


def plot_fig4_edge_pareto(data: dict) -> None:
    p1, p2, p3, p4 = data["p1"], data["p2"], data["p3"], data["p4"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Total Deployed Size (MB) vs Full 5 MB Test BPB Pareto Frontier ---
    points_bitnet = [
        ("5.5M BitNet\n(2.94 MB)",   p1["V51_Hipp_BitNet"]["size"]["total_deployed_mb"],       p1["V51_Hipp_BitNet"]["test_bpb"],       (-6, 10)),
        ("12M ZeroStatic\n(2.98 MB)",p2["V51_ZeroStatic_BitNet"]["size"]["total_deployed_mb"], p2["V51_ZeroStatic_BitNet"]["test_bpb"], (-10, -28)),
        ("12M BitNet\n(4.41 MB)",    p2["V51_Hipp_BitNet"]["size"]["total_deployed_mb"],       p2["V51_Hipp_BitNet"]["test_bpb"],       (6, 10)),
        ("28.5M BitNet\n(7.97 MB)",  p3["V51_Hipp_BitNet"]["size"]["total_deployed_mb"],       p3["V51_Hipp_BitNet"]["test_bpb"],       (8, -14)),
    ]
    points_bf16 = [
        ("5.5M V5.1 BF16",  p1["V51_Hipp_BF16"]["size"]["total_deployed_mb"],  p1["V51_Hipp_BF16"]["test_bpb"],  (-5, -18)),
        ("12M V5.1 BF16",   p2["V51_Hipp_BF16"]["size"]["total_deployed_mb"],  p2["V51_Hipp_BF16"]["test_bpb"],  (6, -15)),
        ("28.5M V5.1 BF16", p3["V51_Hipp_BF16"]["size"]["total_deployed_mb"],  p3["V51_Hipp_BF16"]["test_bpb"],  (-60, -15)),
    ]
    points_ext = [
        ("5.5M GDN",  p1["Ext_GatedDeltaNet_BF16"]["size"]["total_deployed_mb"], p1["Ext_GatedDeltaNet_BF16"]["test_bpb"], PALETTE["gdn"], "^"),
        ("12M GDN",   p2["Ext_GatedDeltaNet_BF16"]["size"]["total_deployed_mb"], p2["Ext_GatedDeltaNet_BF16"]["test_bpb"], PALETTE["gdn"], "^"),
        ("28.5M GDN", p3["Ext_GatedDeltaNet_BF16"]["size"]["total_deployed_mb"], p3["Ext_GatedDeltaNet_BF16"]["test_bpb"], PALETTE["gdn"], "^"),
        ("5.5M RoPE", p1["Ext_RoPE_Transformer_BF16"]["size"]["total_deployed_mb"], p1["Ext_RoPE_Transformer_BF16"]["test_bpb"], PALETTE["rope"], "s"),
        ("12M RoPE",  p2["Ext_RoPE_Transformer_BF16"]["size"]["total_deployed_mb"], p2["Ext_RoPE_Transformer_BF16"]["test_bpb"], PALETTE["rope"], "s"),
    ]

    # Plot Pareto frontier connecting 1.58-bit BitNet models
    pb_x = [p[1] for p in points_bitnet]
    pb_y = [p[2] for p in points_bitnet]
    ax1.plot([pb_x[1], pb_x[2], pb_x[3]], [pb_y[1], pb_y[2], pb_y[3]], "-", color=PALETTE["v51_bitnet"], lw=2.2, alpha=0.8)
    ax1.scatter(pb_x, pb_y, s=140, marker="*", color=PALETTE["v51_bitnet"], zorder=6, label="EP-BitNet v5.1 1.58-bit (Pareto Frontier)")
    for lbl, x, y, (dx, dy) in points_bitnet:
        ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, color="#065f46", fontweight="bold")

    ax1.plot([p[1] for p in points_bf16], [p[2] for p in points_bf16], "-o", color=PALETTE["v51_bf16"], lw=2.0, ms=7.5, label="EP-BitNet v5.1 BF16")
    for lbl, x, y, (dx, dy) in points_bf16:
        ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color=PALETTE["v51_bf16"])

    seen = set()
    for lbl, x, y, col, mk in points_ext:
        leg = "Gated DeltaNet BF16" if "GDN" in lbl else "RoPE Transformer BF16"
        ax1.scatter([x], [y], s=65, marker=mk, color=col, zorder=5, label=leg if leg not in seen else None)
        seen.add(leg)
        ax1.annotate(lbl, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.8, color=col)

    ax1.set_xscale("log")
    ax1.set_xticks([3, 5, 10, 20, 50])
    ax1.set_xticklabels(["3 MB", "5 MB", "10 MB", "20 MB", "50 MB"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(2.3, 85)
    ax1.set_ylim(1.305, 1.555)
    ax1.set_xlabel("Total Deployed Model + Static Prior Size (MB, Log Scale)")
    ax1.set_ylabel("Full 5 MB enwik8 Test BPB (L=1024)")
    ax1.set_title("A. Deployed Footprint vs. Quality Pareto Frontier")
    ax1.legend(loc="upper right", fontsize=8.2)

    # --- Panel B: Native C++20 EPZ2 AVX-512 Speedup & Throughput across Scales ---
    exp = p4["epz2_exports"]
    order = [
        ("small6_V51_Hipp_BitNet",     "5.5M\n(3.74 MB)"),
        ("base_V51_ZeroStatic_BitNet", "12M ZeroSt.\n(4.35 MB)"),
        ("base_V51_Hipp_BitNet",       "12M Base\n(5.81 MB)"),
        ("large_V51_Hipp_BitNet",      "28.5M Large\n(10.67 MB)"),
    ]
    x2 = np.arange(len(order))
    fp32_bps = [exp[k]["fp32_1c_Bps"] for k, _ in order]
    avx_bps = [exp[k]["avx512_1c_Bps"] for k, _ in order]
    speedups = [exp[k]["speedup_1c_vs_fp32"] for k, _ in order]
    s16_bps = [exp[k]["avx512_16s_Bps"] / 1000.0 for k, _ in order]

    w = 0.34
    ax2.bar(x2 - w / 2, fp32_bps, width=w, color=PALETTE["fp32"], label="C++ AVX-512 FP32 FMA (1-Core)")
    bars_a = ax2.bar(x2 + w / 2, avx_bps, width=w, color=PALETTE["v51_bitnet"], label="C++ 2-Bit AVX-512 VNNI (1-Core)")

    for i, (b, sp, k16) in enumerate(zip(bars_a, speedups, s16_bps)):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 130, f"{sp:.2f}×\n({h:.0f} B/s)\n16s: {k16:.1f}k",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=9.0)
    ax2.set_ylabel("End-to-End Streaming Compression Speed (Bytes / sec)")
    ax2.set_ylim(0, max(avx_bps) * 1.32)
    ax2.set_title("B. Native C++20 EPZ2 AVX-512 Scaling Law (AMD Zen 5)")
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig4_v51_edge_pareto_and_avx512")


def main() -> None:
    data = load_all()
    plot_fig1_scaling_law(data)
    plot_fig2_public_ood(data)
    plot_fig3_multiscale_ac(data)
    plot_fig4_edge_pareto(data)
    print("\nALL 4 V5.1 PUBLICATION FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
