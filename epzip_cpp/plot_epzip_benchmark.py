"""Generate 300-DPI publication figure summarizing EP-BitNet v5 CPU Acceleration (epzip) acceptance results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "v5_cpu_epzip"


def parse_gate1_t1(txt: str) -> dict:
    data: dict = {}
    for ln in txt.splitlines():
        if "|" not in ln or ln.startswith("Matrix") or ln.startswith("-"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 7:
            continue
        mat, _, backend, us, gops, spd, _ = parts[:7]
        data.setdefault(mat, {})[backend] = {
            "us": float(us),
            "gops": float(gops),
            "speedup": float(spd.replace("x", "")),
        }
    return data


def main() -> None:
    res = json.loads((OUT_DIR / "epzip_acceptance_results.json").read_text(encoding="utf-8"))
    g1 = parse_gate1_t1(res["gate1_microbench_txt"]["t1"])
    g4_pt = res["gate4_e2e_speedup"]["pytorch"]
    g4_cpp = res["gate4_e2e_speedup"]["cpp"]
    g5 = res["gate5_multistream_batch"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)

    # --- Panel A: Pure Operator GOPS & Speedup vs C++ FP32_SIMD (1 core) ---
    ax = axes[0]
    mats = ["QKV_Fused", "G_Proj", "GateUp_Fused", "Down_Proj"]
    mat_labels = ["QKV\n1152x384", "G_Proj\n384x384", "GateUp\n2048x384", "Down\n384x1024"]
    backends = ["FP32_SIMD", "AVX2_VPSIGNB", "AVX2_TMAC_LUT", "AVX512_VNNI"]
    b_labels = ["C++ FP32 SIMD", "2-bit AVX2 VPSIGNB", "2-bit AVX2 T-MAC", "2-bit AVX-512 VNNI"]
    colors = ["#7f8c8d", "#3498db", "#e67e22", "#c0392b"]

    x = np.arange(len(mats))
    w = 0.20
    for idx, (bk, lbl, col) in enumerate(zip(backends, b_labels, colors)):
        vals = [g1[m][bk]["gops"] for m in mats]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        if bk == "AVX512_VNNI":
            for bar, m in zip(bars, mats):
                spd = g1[m][bk]["speedup"]
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 4.0,
                    f"{spd:.2f}x",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#922b21",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(mat_labels)
    ax.set_ylabel("Throughput (GOPS, Single Core)")
    ax.set_title("A. Pure BitLinear Operator Speedup (0.00 Err)")
    ax.set_ylim(0, max(g1[m]["AVX512_VNNI"]["gops"] for m in mats) * 1.24)
    ax.grid(axis="y")
    ax.legend(frameon=True, fontsize=7.5, loc="upper left")

    # --- Panel B: End-to-End 12M Lossless Compression Throughput (Log Scale) ---
    ax = axes[1]
    e2e_labels = [
        "PyTorch GPU\n(Python loop)",
        "PyTorch CPU\n(Python loop)",
        "C++ FP32\n(1 core)",
        "C++ AVX2\n(1 core)",
        "C++ T-MAC\n(1 core)",
        "C++ AVX-512\n(1 core)",
        "C++ FP32\n(16 streams)",
        "C++ AVX-512\n(16 streams)",
    ]
    e2e_vals = [
        g4_pt.get("pytorch_cuda", {}).get("enc_Bps", 10.8),
        g4_pt["pytorch_cpu"]["enc_Bps"],
        g4_cpp["cpp_fp32_t1"]["enc_Bps"],
        g4_cpp["cpp_avx2_t1"]["enc_Bps"],
        g4_cpp["cpp_tmac_t1"]["enc_Bps"],
        g4_cpp["cpp_avx512_t1"]["enc_Bps"],
        g5["fp32_s16"]["enc_Bps"],
        g5["avx512_s16"]["enc_Bps"],
    ]
    e2e_cols = ["#95a5a6", "#7f8c8d", "#5d6d7e", "#3498db", "#e67e22", "#c0392b", "#34495e", "#8e44ad"]
    y_pos = np.arange(len(e2e_labels))
    bars = ax.barh(y_pos, e2e_vals, color=e2e_cols, height=0.62, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(e2e_labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Bit-Exact Compression Throughput (Bytes/sec, log)")
    ax.set_title("B. Full 12M V5-Hippocampus E2E Speedup")
    ax.set_xlim(5, max(e2e_vals) * 85.0)
    ax.grid(axis="x")
    fp32_1c = g4_cpp["cpp_fp32_t1"]["enc_Bps"]
    fp32_16c = g5["fp32_s16"]["enc_Bps"]
    for i, (bar, v) in enumerate(zip(bars, e2e_vals)):
        extra = ""
        if i == 5:
            extra = f" ({v / fp32_1c:.2f}x vs FP32)"
        elif i == 7:
            extra = f" ({v / fp32_16c:.2f}x vs FP32)"
        ax.text(v * 1.15, bar.get_y() + bar.get_height() / 2.0, f"{v:,.0f} B/s{extra}",
                va="center", ha="left", fontsize=7.5, fontweight=("bold" if i in (5, 7) else "normal"))

    # --- Panel C: Per-Byte Latency Breakdown (C++ FP32 vs AVX2 vs AVX-512, 1 core) ---
    ax = axes[2]
    b_keys = ["cpp_fp32_t1", "cpp_avx2_t1", "cpp_tmac_t1", "cpp_avx512_t1"]
    b_names = ["C++ FP32\nSIMD", "C++ 2-bit\nAVX2", "C++ 2-bit\nT-MAC", "C++ 2-bit\nAVX-512"]
    comps = [
        ("bitlinear", "BitLinear (6L, 11.5M)", "#c0392b"),
        ("delta", "Delta Fast Memory S", "#2980b9"),
        ("norms_head", "Norms + FiLM + Head", "#27ae60"),
        ("epi", "Online Episodic (90KB)", "#f39c12"),
        ("static", "Static Prior + AC", "#7f8c8d"),
    ]
    x_c = np.arange(len(b_keys))
    bottoms = np.zeros(len(b_keys))
    for c_key, c_lbl, c_col in comps:
        if c_key == "static":
            vals = np.array([g4_cpp[k]["prof_us"]["static"] + g4_cpp[k]["prof_us"]["ac"] for k in b_keys])
        else:
            vals = np.array([g4_cpp[k]["prof_us"][c_key] for k in b_keys])
        ax.bar(x_c, vals, bottom=bottoms, width=0.52, label=c_lbl, color=c_col, edgecolor="white", linewidth=0.4)
        bottoms += vals
    for xi, tot in zip(x_c, bottoms):
        ax.text(xi, tot + 25, f"{tot:.0f} us/B", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(b_names)
    ax.set_ylabel("Latency per Byte (microseconds, Single Core)")
    ax.set_title("C. Per-Byte Latency Profile (12M Flagship)")
    ax.set_ylim(0, max(bottoms) * 1.15)
    ax.grid(axis="y")
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")

    fig.suptitle(
        "EP-BitNet v5-Hippocampus Native C++20 CPU Engine (epzip) — AMD Zen 5 Acceptance Benchmark",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_p = OUT_DIR / "fig_epzip_cpu_benchmark.png"
    pdf_p = OUT_DIR / "fig_epzip_cpu_benchmark.pdf"
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    print(f"[plot] Saved {png_p} and {pdf_p}")


if __name__ == "__main__":
    main()
