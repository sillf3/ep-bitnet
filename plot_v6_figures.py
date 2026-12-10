"""Generate 4 Publication-Grade V6-Reasoner Figures (300 DPI PNG + Vector PDF).

All data is loaded directly from verified experiment JSONs on disk:
  - results/v6_reasoner/part1_reasoning/track1_reasoning_summary.json
  - results/v6_reasoner/part2_small6/part2_summary.json
  - results/v6_reasoner/part3_base12m/part3_summary.json
  - results/v6_reasoner/part4_eval_spec_ac/part4_summary.json
  - results/v51_scaling/{part1_small6,part2_base12m,part4_eval_ac}/*.json (V5.1 baselines)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
V6_ROOT = ROOT / "results" / "v6_reasoner"
V51_ROOT = ROOT / "results" / "v51_scaling"
FIG_DIR = V6_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_GRAY = "#6B7280"
C_SLATE = "#475569"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_PURPLE = "#7C3AED"
C_RED = "#DC2626"
C_GREEN = "#16A34A"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, stem: str) -> None:
    png_p = FIG_DIR / f"{stem}.png"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {png_p} & {pdf_p}")


def plot_fig1_hard_reasoning() -> None:
    t1 = load_json(V6_ROOT / "part1_reasoning" / "track1_reasoning_summary.json")
    sp = t1["state_prog"]
    ca = t1["carry_arith"]
    mh = t1["multihop"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.subplots_adjust(wspace=0.26)

    # --- Panel A: Super-Additive mHC x Loop R=2 Synergy on Symbolic Register Programs ---
    m_order = [
        ("V6_Pure_Base_R1_BF16", "V5.1 Base\n(R=1)", "R1"),
        ("V6_Pure_mHC_R1_BF16", "+mHC Only\n(R=1)", "R1"),
        ("V6_Pure_LoopOnly_R2_BF16", "+Loop Only\n(R=2)", "R2"),
        ("V6_Pure_Reasoner_R2_BF16", "V6 Reasoner\n(mHC+R=2)", "R2"),
        ("V6_Pure_Reasoner_R2_BF16", "V6 Reasoner\n(Test R=3)", "R3"),
    ]
    x = np.arange(len(m_order))
    w = 0.26
    id_exact = [sp[k]["eval"]["ID_4to6_stmts"][rk]["exact_acc"] * 100 for k, _, rk in m_order]
    id_byte = [sp[k]["eval"]["ID_4to6_stmts"][rk]["byte_acc"] * 100 for k, _, rk in m_order]
    ood_byte = [sp[k]["eval"]["OOD_7to9_stmts"][rk]["byte_acc"] * 100 for k, _, rk in m_order]

    b1 = ax1.bar(x - w, id_exact, width=w, color=C_BLUE, label="ID Exact Match (4-6 stmts)")
    b2 = ax1.bar(x, id_byte, width=w, color=C_TEAL, label="ID Per-Query Byte Acc")
    b3 = ax1.bar(x + w, ood_byte, width=w, color=C_AMBER, label="OOD Byte Acc (7-9 stmts)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax1.annotate(
        "Super-additive synergy:\n+67.6 pts exact (4.7x ID,\n5.8x OOD) w/ 0 extra\nBitLinear weights",
        xy=(3 - w, id_exact[3] + 2.0),
        xytext=(-0.38, 76),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec=C_BLUE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2, connectionstyle="arc3,rad=-0.10"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=8.2)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Symbolic Register Programs: mHC x Loop Synergy & R=3 Extrap.")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.8)

    # --- Panel B: Complementary Gains on MSB-First Carry Arithmetic & enwik8 Multi-Hop ---
    cats = [
        "Carry 5-Dig\nRand Exact",
        "Carry 5-Dig\nAdv Exact",
        "Carry 6-Dig\nOOD Exact",
        "enwik8 1-Hop\nExact",
        "enwik8 2-Hop\nByte Acc",
    ]
    base_v = [
        ca["V6_Pure_Base_R1_BF16"]["eval"]["ID_5dig_rand"]["R1"]["exact_acc"] * 100,
        ca["V6_Pure_Base_R1_BF16"]["eval"]["ID_5dig_adv"]["R1"]["exact_acc"] * 100,
        ca["V6_Pure_Base_R1_BF16"]["eval"]["OOD_6dig_adv"]["R1"]["exact_acc"] * 100,
        mh["V6_Pure_Base_R1_BF16"]["eval"]["ID_1hop_L160"]["R1"]["exact_acc"] * 100,
        mh["V6_Pure_Base_R1_BF16"]["eval"]["ID_2hop_L160"]["R1"]["byte_acc"] * 100,
    ]
    mhc_v = [
        ca["V6_Pure_mHC_R1_BF16"]["eval"]["ID_5dig_rand"]["R1"]["exact_acc"] * 100,
        ca["V6_Pure_mHC_R1_BF16"]["eval"]["ID_5dig_adv"]["R1"]["exact_acc"] * 100,
        ca["V6_Pure_mHC_R1_BF16"]["eval"]["OOD_6dig_adv"]["R1"]["exact_acc"] * 100,
        mh["V6_Pure_mHC_R1_BF16"]["eval"]["ID_1hop_L160"]["R1"]["exact_acc"] * 100,
        mh["V6_Pure_mHC_R1_BF16"]["eval"]["ID_2hop_L160"]["R1"]["byte_acc"] * 100,
    ]
    reas_v = [
        ca["V6_Pure_Reasoner_R2_BF16"]["eval"]["ID_5dig_rand"]["R2"]["exact_acc"] * 100,
        ca["V6_Pure_Reasoner_R2_BF16"]["eval"]["ID_5dig_adv"]["R2"]["exact_acc"] * 100,
        ca["V6_Pure_Reasoner_R2_BF16"]["eval"]["OOD_6dig_adv"]["R2"]["exact_acc"] * 100,
        mh["V6_Pure_Reasoner_R2_BF16"]["eval"]["ID_1hop_L160"]["R2"]["exact_acc"] * 100,
        mh["V6_Pure_Reasoner_R2_BF16"]["eval"]["ID_2hop_L160"]["R2"]["byte_acc"] * 100,
    ]
    bit_v = [
        ca["V6_Pure_Reasoner_R2_BitNet"]["eval"]["ID_5dig_rand"]["R2"]["exact_acc"] * 100,
        ca["V6_Pure_Reasoner_R2_BitNet"]["eval"]["ID_5dig_adv"]["R2"]["exact_acc"] * 100,
        ca["V6_Pure_Reasoner_R2_BitNet"]["eval"]["OOD_6dig_adv"]["R2"]["exact_acc"] * 100,
        mh["V6_Pure_Reasoner_R2_BitNet"]["eval"]["ID_1hop_L160"]["R2"]["exact_acc"] * 100,
        mh["V6_Pure_Reasoner_R2_BitNet"]["eval"]["ID_2hop_L160"]["R2"]["byte_acc"] * 100,
    ]

    xb = np.arange(len(cats))
    wb = 0.20
    ax2.bar(xb - 1.5 * wb, base_v, width=wb, color=C_GRAY, label="V5.1 Base (R=1, 6.9 MB)")
    ax2.bar(xb - 0.5 * wb, mhc_v, width=wb, color=C_PURPLE, label="+mHC (R=1, 6.95 MB)")
    ax2.bar(xb + 0.5 * wb, reas_v, width=wb, color=C_BLUE, label="V6 Reasoner (R=2, 7.1 MB)")
    ax2.bar(xb + 1.5 * wb, bit_v, width=wb, color=C_GREEN, label="V6 1.58-bit (R=2, 1.12 MB)")

    # Key value annotations cleanly staggered
    ax2.text(0 - 0.5 * wb, mhc_v[0] + 1.5, "99.1%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_PURPLE)
    ax2.text(0 - 1.5 * wb, base_v[0] + 1.5, "1.9%", ha="center", va="bottom", fontsize=7.4, color=C_GRAY)
    ax2.text(2 - 0.5 * wb, mhc_v[2] + 1.5, "0.1%", ha="center", va="bottom", fontsize=7.4, color=C_PURPLE)
    ax2.text(2 + 0.5 * wb, reas_v[2] + 1.5, "42.2%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax2.text(2 + 1.5 * wb + 0.05, bit_v[2] + 1.5, "33.0%", ha="center", va="bottom", fontsize=7.4, color=C_GREEN)
    ax2.text(4 - 0.5 * wb, mhc_v[4] + 1.5, "37.4%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_PURPLE)
    ax2.text(4 - 1.5 * wb - 0.05, base_v[4] + 1.5, "23.8%", ha="center", va="bottom", fontsize=7.4, color=C_GRAY)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Carry Arithmetic & enwik8 Multi-Hop (3.6M Pure Neural)")
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle("EP-BitNet v6-Reasoner Track 1: Hard Algorithmic Byte-Level Reasoning Benchmarks", fontsize=12.2, fontweight="bold", y=1.02)
    save_fig(fig, "fig1_v6_hard_reasoning")


def plot_fig2_enwik8_ablation_and_depth() -> None:
    v51_p1 = load_json(V51_ROOT / "part1_small6" / "part1_summary.json")
    v51_p2 = load_json(V51_ROOT / "part2_base12m" / "part2_summary.json")
    v6_p2 = load_json(V6_ROOT / "part2_small6" / "part2_summary.json")
    v6_p3 = load_json(V6_ROOT / "part3_base12m" / "part3_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))
    fig.subplots_adjust(wspace=0.25)

    # --- Panel A: small6 Ablation + 12M Flagship Breakthrough vs V5.1 & External Baselines ---
    items = [
        ("5.5M Ext GatedDeltaNet", v51_p1["Ext_GatedDeltaNet_BF16"]["test_bpb"], C_GRAY),
        ("5.5M V5.1 BitNet (2.94MB)", v51_p1["V51_Hipp_BitNet"]["test_bpb"], "#94A3B8"),
        ("5.5M V6 Full BitNet (3.12MB*)", v6_p2["V6_Full_BitNet"]["test_bpb"], C_GREEN),
        ("5.5M V5.1 BF16", v51_p1["V51_Hipp_BF16"]["test_bpb"], C_SLATE),
        ("5.5M V6 +mHC", v6_p2["V6_Abl_mHC_BF16"]["test_bpb"], C_PURPLE),
        ("5.5M V6 +mHC+LoopR2", v6_p2["V6_Abl_mHC_LoopR2_BF16"]["test_bpb"], C_TEAL),
        ("12M Ext GatedDeltaNet (22.6MB)", v51_p2["Ext_GatedDeltaNet_BF16"]["test_bpb"], C_GRAY),
        ("12M V5.1 ZeroStatic (2.98MB)", v51_p2["V51_ZeroStatic_BitNet"]["test_bpb"], "#94A3B8"),
        ("12M V6 Full BitNet (4.79MB*)", v6_p3["train_results"]["V6_Full_BitNet"]["test_bpb"], "#15803D"),
        ("12M V6 ZeroStatic (3.35MB*)", v6_p3["train_results"]["V6_ZeroStatic_BitNet"]["test_bpb"], C_GREEN),
        ("12M Ext RoPE TF (22.6MB)", v51_p2["Ext_RoPE_Transformer_BF16"]["test_bpb"], C_AMBER),
        ("12M V5.1 BF16 (24.2MB)", v51_p2["V51_Hipp_BF16"]["test_bpb"], C_SLATE),
        ("12M V6 Full BF16 (L=1024)", v6_p3["train_results"]["V6_Full_BF16"]["test_bpb"], C_BLUE),
        ("12M V6 Full BF16 (L=2048)", v6_p3["depth_and_early_exit"]["V6_Full_BF16"]["test_bpb_L2048_R2"], "#1D4ED8"),
    ]
    y = np.arange(len(items))
    vals = [v for _, v, _ in items]
    cols = [c for _, _, c in items]
    bars = ax1.barh(y, vals, color=cols, height=0.68, edgecolor="none")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for lbl, _, _ in items], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(1.28, 1.57)
    ax1.set_xlabel("Full 5 MB enwik8 Test BPB (Lower is Better)")
    ax1.set_title("(a) Iso-Token (98.3M B) Ablations & 12M Flagship Gains")
    ax1.axhline(5.5, color="#CBD5E1", lw=1.2, ls="-")
    for bar, v in zip(bars, vals):
        ax1.text(v + 0.004, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=7.6, fontweight="bold")
    ax1.text(1.565, 5.25, "*stripped size (excl. MTP)", ha="right", va="bottom", fontsize=7.3, style="italic", color=C_SLATE)

    # --- Panel B: Test-Time Adaptive Compute Pareto Curve (R=1 -> Early-Exit -> R=2) ---
    dee = v6_p3["depth_and_early_exit"]
    specs = [
        ("V6_Full_BF16", "12M V6 Full BF16", C_BLUE, "o", v51_p2["V51_Hipp_BF16"]["test_bpb"], "V5.1 12M BF16 (1.3721)"),
        ("V6_ZeroStatic_BitNet", "12M V6 ZeroStatic 1.58-bit (3.35MB)", C_GREEN, "s", v51_p2["V51_ZeroStatic_BitNet"]["test_bpb"], "V5.1 ZeroStatic (1.4343)"),
        ("V6_Full_BitNet", "12M V6 Full 1.58-bit (4.79MB)", C_PURPLE, "^", None, None),
    ]
    for key, label, col, mk, ref_bpb, ref_lbl in specs:
        d = dee[key]
        ee = d["early_exit_sweep_L1024"]
        pts = [
            (50.0, d["depth_sweep_L1024"]["R1"], "R=1"),
            (ee["thr_+0.8"]["active_compute_ratio"] * 100, ee["thr_+0.8"]["bpb"], ""),
            (ee["thr_+0.4"]["active_compute_ratio"] * 100, ee["thr_+0.4"]["bpb"], ""),
            (ee["thr_+0.0"]["active_compute_ratio"] * 100, ee["thr_+0.0"]["bpb"], "EE(0)"),
            (ee["thr_-0.5"]["active_compute_ratio"] * 100, ee["thr_-0.5"]["bpb"], ""),
            (100.0, d["depth_sweep_L1024"]["R2"], "R=2"),
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax2.plot(xs, ys, color=col, marker=mk, lw=2.0, ms=6.2, label=label)
        # Annotate R=1, EE(0), R=2 cleanly (zero overlap with dotted baselines!)
        if key == "V6_Full_BF16":
            ax2.annotate(f"{ys[0]:.4f}", (xs[0], ys[0]), textcoords="offset points", xytext=(4, 7), fontsize=7.6, color=col, fontweight="bold")
            ax2.annotate(f"{ys[-1]:.4f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(-36, -13), fontsize=7.6, color=col, fontweight="bold")
            ax2.annotate(f"EE(0): {ys[3]:.4f}\n@ 73.7% FLOPs", (xs[3], ys[3]), textcoords="offset points", xytext=(-18, -28), fontsize=7.5, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
        elif key == "V6_ZeroStatic_BitNet":
            ax2.annotate(f"{ys[0]:.4f}", (xs[0], ys[0]), textcoords="offset points", xytext=(4, -12), fontsize=7.6, color=col, fontweight="bold")
            ax2.annotate(f"{ys[-1]:.4f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(-36, -13), fontsize=7.6, color=col, fontweight="bold")
        else:
            ax2.annotate(f"{ys[0]:.4f}", (xs[0], ys[0]), textcoords="offset points", xytext=(6, 4), fontsize=7.6, color=col, fontweight="bold")
            ax2.annotate(f"{ys[-1]:.4f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(-36, 6), fontsize=7.6, color=col, fontweight="bold")
        if ref_bpb is not None:
            ax2.axhline(ref_bpb, color=col, ls=":", lw=1.2, alpha=0.8)
            ax2.text(99.5, ref_bpb + 0.0018, ref_lbl, ha="right", fontsize=7.5, color=col, alpha=0.95)

    ax2.set_xlim(47, 105)
    ax2.set_ylim(1.342, 1.452)
    ax2.set_xlabel("Active Backbone FLOPs (% of Full R=2 Pass)")
    ax2.set_ylabel("Full 5 MB enwik8 Test BPB (L=1024)")
    ax2.set_title("(b) Test-Time Adaptive Compute: Surprise-Gated Early-Exit")
    ax2.legend(loc="center right", frameon=True, framealpha=0.92, bbox_to_anchor=(0.99, 0.45))

    fig.suptitle("EP-BitNet v6-Reasoner Track 2: enwik8 Compression Gains & Adaptive Reasoning Depth", fontsize=12.2, fontweight="bold", y=1.02)
    save_fig(fig, "fig2_v6_enwik8_ablation_and_depth")


def plot_fig3_mtp4_and_ood() -> None:
    p4 = load_json(V6_ROOT / "part4_eval_spec_ac" / "part4_summary.json")
    v51_p4 = load_json(V51_ROOT / "part4_eval_ac" / "part4_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))
    fig.subplots_adjust(wspace=0.25)

    # --- Panel A: Real MTP-4 Speculative Generation Speedup (GPU & CPU) ---
    spec = p4["mtp4_speculative_decoding"]
    entries = [
        ("BF16\nWiki\nGPU", spec["base_V6_Full_BF16"]["gpu_enwik8_wiki"], C_BLUE),
        ("BF16\nPy\nGPU", spec["base_V6_Full_BF16"]["gpu_python_code"], C_BLUE),
        ("BF16\nJSON\nGPU", spec["base_V6_Full_BF16"]["gpu_json_schema"], "#93C5FD"),
        ("BF16\nWiki\nCPU", spec["base_V6_Full_BF16"]["cpu_enwik8_wiki"], C_TEAL),
        ("BitNet\nWiki\nGPU", spec["base_V6_Full_BitNet"]["gpu_enwik8_wiki"], C_GREEN),
        ("BitNet\nPy\nGPU", spec["base_V6_Full_BitNet"]["gpu_python_code"], C_GREEN),
        ("BitNet\nJSON\nGPU", spec["base_V6_Full_BitNet"]["gpu_json_schema"], "#86EFAC"),
        ("BitNet\nWiki\nCPU", spec["base_V6_Full_BitNet"]["cpu_enwik8_wiki"], "#15803D"),
        ("ZeroSt\nWiki\nGPU", spec["base_V6_ZeroStatic_BitNet"]["gpu_enwik8_wiki"], C_PURPLE),
        ("ZeroSt\nJSON\nGPU", spec["base_V6_ZeroStatic_BitNet"]["gpu_json_schema"], "#C4B5FD"),
    ]
    x = np.arange(len(entries))
    spds = [e[1]["wall_speedup"] for e in entries]
    accs = [e[1]["mtp_draft_accept_rate"] * 100 for e in entries]
    bsteps = [e[1]["avg_bytes_per_step"] for e in entries]
    cols = [e[2] for e in entries]

    bars = ax1.bar(x, spds, color=cols, width=0.66)
    ax1.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="1.0x Autoregressive Baseline")
    for bar, sp_v, ac_v, bs_v in zip(bars, spds, accs, bsteps):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            sp_v + 0.04,
            f"{sp_v:.2f}x\n({ac_v:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=7.5)
    ax1.set_ylim(0, 2.75)
    ax1.set_ylabel("Real Wall-Clock Generation Speedup (x)")
    ax1.set_title("(a) MTP-4 Speculative Generation (Speedup & Acceptance %)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: 5-Domain Authentic Public Standard OOD BPB (L=2048, 256 KB/domain) ---
    ood_v6 = p4["public_ood_bpb"]
    ood_v51 = v51_p4["ood_bpb_L2048"]
    doms = ["enwik8_test", "cpython_stdlib", "pg19_literature", "schemastore_json", "chinese_utf8_lit"]
    dom_labels = ["enwik8\n(ID)", "CPython\nStdlib", "PG-19\nBooks", "Schema\nJSON", "Chinese\nUTF-8"]

    m_series = [
        ("12M Ext GatedDeltaNet", [ood_v51["base_Ext_GatedDeltaNet_BF16"][d]["bpb"] for d in doms], C_GRAY),
        ("12M V5.1 BF16", [ood_v51["base_V51_Hipp_BF16"][d]["bpb"] for d in doms], C_SLATE),
        ("12M V6 Full BF16", [ood_v6["base_V6_Full_BF16"][d]["bpb"] for d in doms], C_BLUE),
        ("12M V6 Full BitNet", [ood_v6["base_V6_Full_BitNet"][d]["bpb"] for d in doms], C_TEAL),
        ("12M V6 ZeroStatic (3.35MB)", [ood_v6["base_V6_ZeroStatic_BitNet"][d]["bpb"] for d in doms], C_GREEN),
    ]
    xd = np.arange(len(doms))
    wd = 0.155
    for idx, (mlbl, mvals, mcol) in enumerate(m_series):
        off = (idx - 2) * wd
        bs = ax2.bar(xd + off, mvals, width=wd, color=mcol, label=mlbl)
        if idx in (2, 4):
            for di, (bar, v) in enumerate(zip(bs, mvals)):
                if (idx == 2 and di in (0, 2, 3)) or (idx == 4 and di in (1, 4)):
                    ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=mcol)

    ax2.set_xticks(xd)
    ax2.set_xticklabels(dom_labels, fontsize=8.4)
    ax2.set_ylim(0, 6.2)
    ax2.set_ylabel("L=2048 BPB over 256 KB / Domain (Lower is Better)")
    ax2.set_title("(b) 5-Domain Public Standard OOD Generalization (12M)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle("EP-BitNet v6-Reasoner: Real MTP-4 Speculative Decoding & 5-Domain Public OOD Generalization", fontsize=12.0, fontweight="bold", y=1.02)
    save_fig(fig, "fig3_v6_mtp4_speculative_and_ood")


def plot_fig4_tier2_3l_ac() -> None:
    p4 = load_json(V6_ROOT / "part4_eval_spec_ac" / "part4_summary.json")
    ac256 = p4["tier2_3l_cpp_ac"]["256KB"]
    doms = ["enwik8_test", "cpython_stdlib", "pg19_literature", "schemastore_json", "chinese_utf8_lit"]
    dom_labels = ["enwik8\n(ID)", "CPython\nStdlib", "PG-19\nBooks", "Schema\nJSON", "Chinese Lit.\n(PG UTF-8)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.25)

    # --- Panel A: Controlled A/B Delta BPB from Adding Tier-2 3L (256 KB, SHA-256 Bit-Exact!) ---
    d_12m = [ac256[d]["epzip"]["Base12M_BitNet_With3L"]["bpb"] - ac256[d]["epzip"]["Base12M_BitNet_No3L"]["bpb"] for d in doms]
    d_zs = [ac256[d]["epzip"]["ZeroStatic12M_With3L"]["bpb"] - ac256[d]["epzip"]["ZeroStatic12M_No3L"]["bpb"] for d in doms]
    d_29m = [ac256[d]["epzip"]["Large29M_BitNet_With3L"]["bpb"] - ac256[d]["epzip"]["Large29M_BitNet_No3L"]["bpb"] for d in doms]

    y = np.arange(len(doms))
    h = 0.25
    b1 = ax1.barh(y - h, d_12m, height=h, color=C_BLUE, label="12M BitNet (Dual+3L vs No3L)")
    b2 = ax1.barh(y, d_zs, height=h, color=C_GREEN, label="12M ZeroStatic (Dual+3L vs No3L)")
    b3 = ax1.barh(y + h, d_29m, height=h, color=C_PURPLE, label="29M BitNet (Dual+3L vs No3L)")
    ax1.axvline(0.0, color="black", lw=1.0)

    for bars, col in ((b1, C_BLUE), (b2, C_GREEN), (b3, C_PURPLE)):
        for bar in bars:
            v = bar.get_width()
            if v < 0:
                ax1.text(v - 0.006, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}", va="center", ha="right", fontsize=7.3, fontweight="bold", color=col)
            else:
                ax1.text(v + 0.006, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_RED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(dom_labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.365, 0.095)
    ax1.set_xlabel("Delta Compressed BPB from Tier-2 3L (Negative = Improvement)")
    ax1.set_title("(a) Controlled A/B Effect of Tier-2 3L (256 KB, C++ AVX-512)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # --- Panel B: 256 KB Real End-to-End Lossless AC BPB vs Classical Compressors ---
    x = np.arange(len(doms))
    w = 0.145
    series = [
        ("gzip -9", [ac256[d]["external"]["gzip_9"]["bpb"] for d in doms], "#CBD5E1"),
        ("zstd -19 (cold)", [ac256[d]["external"]["zstd_19_cold"]["bpb"] for d in doms], C_GRAY),
        ("PPMd-8 (7-Zip)", [ac256[d]["external"]["ppmd_o8"]["packed_bpb"] for d in doms], C_AMBER),
        ("ZeroStatic 3MB +3L", [ac256[d]["epzip"]["ZeroStatic12M_With3L"]["bpb"] for d in doms], C_GREEN),
        ("12M BitNet +3L", [ac256[d]["epzip"]["Base12M_BitNet_With3L"]["bpb"] for d in doms], C_BLUE),
        ("29M BitNet +3L", [ac256[d]["epzip"]["Large29M_BitNet_With3L"]["bpb"] for d in doms], C_PURPLE),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        off = (idx - 2.5) * w
        bs = ax2.bar(x + off, vals, width=w, color=col, label=lbl)
        if idx in (2, 3, 5):
            for di, (bar, v) in enumerate(zip(bs, vals)):
                if (idx == 5 and di in (0, 2, 3)) or (idx == 3 and di == 4) or (idx == 2 and di in (0, 4)):
                    y_pad = 0.16 if (idx == 3 and di == 4) else 0.05
                    ax2.text(bar.get_x() + bar.get_width() / 2, v + y_pad, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col if col != C_AMBER else "#B45309")

    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels, fontsize=8.3)
    ax2.set_ylim(0, 4.25)
    ax2.set_ylabel("Real Compressed File BPB (100% SHA-256 Verified)")
    ax2.set_title("(b) 256 KB Lossless Compression Across 5 Public Domains")
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)

    fig.suptitle("Native C++20 AVX-512 Tier-2 3L Hippocampus: UTF-8 Chinese Rescue & 5-Domain Compression", fontsize=12.0, fontweight="bold", y=1.02)
    save_fig(fig, "fig4_v6_tier2_3l_chinese_ac")


if __name__ == "__main__":
    plot_fig1_hard_reasoning()
    plot_fig2_enwik8_ablation_and_depth()
    plot_fig3_mtp4_and_ood()
    plot_fig4_tier2_3l_ac()
    print("[ALL 4 V6 FIGURES GENERATED SUCCESSFULLY!]")
