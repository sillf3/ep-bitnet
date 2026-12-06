"""Generate publication-grade, zero-overlap lossless PNG & vector PDF figures for EP-BitNet v4.

Fixes all P2 visual issues from V3:
  - Fig 1: Anti-Shadowing Universal Effect (Transformer & Linear-SSM) + NaiveCrutch vs Single-Factor Gate Trajectory
  - Fig 2: True Total Deployed Size (Neural + Prior) Pareto + Prior Size Compression Curve (41x reduction)
  - Fig 3: Causal Entropy-MoD Routing on a REAL unmodified enwik8 Test excerpt (no artificial 20-bit spike)
  - Fig 4: Long-Context O(1) vs KV-Cache Memory (512..16384) + Fair Multi-Packet Lossless Compression (vs zstd --train)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import load_enwik8_splits
from src.prior import load_any_prior

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_dir / (stem + '.png')} & .pdf")


def plot_fig1_anti_shadowing(small_dir: Path, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Validation BPB convergence
    curves = [
        ("V4_B0_Transformer", "B0 Transformer (9.7 MB)", "#64748b", "--", "o"),
        ("V4_B0_Plus_AntiShadow", "B0 + 1.4MB Anti-Shadow (-0.155!)", "#0f766e", "-", "D"),
        ("V4_B1_LinearSSM", "B1 Linear-SSM (10.2 MB)", "#1e293b", "-", "s"),
        ("V4_Abl_NaiveCrutch", "Naive Crutch Prior (shadowed!)", "#dc2626", ":", "^"),
        ("V4_Flat_BF16", "V4 Flat SSM + Anti-Shadow", "#2563eb", "-", "*"),
    ]
    for name, label, col, ls, mk in curves:
        p = small_dir / f"{name}.json"
        if not p.exists():
            continue
        d = load_json(p)
        hist = [h for h in d["history"] if h["step"] >= 400]
        xs = [h["step"] for h in hist]
        ys = [h["val_bpb"] for h in hist]
        ax1.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5)

    ax1.set_title("(a) Universal Anti-Shadowing Gain (90 MB enwik8)")
    ax1.set_xlabel("Training Steps (small6 ~5.1M)")
    ax1.set_ylabel("Validation BPB (lower is better)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Learned prior gate trajectory across single-factor ablations
    gates = [
        ("V4_Abl_NaiveCrutch", "Naive Crutch (b0=0, drop=0, aux=0) -> 0.86", "#dc2626", ":", "^"),
        ("V4_Abl_NoPriorDrop", "Aux Loss Only (drop=0, aux=0.5) -> 0.13", "#d97706", "-.", "s"),
        ("V4_Abl_NoAuxLoss", "Prior-Drop Only (drop=0.5, aux=0) -> 0.09", "#7c3aed", "--", "v"),
        ("V4_Flat_BF16", "Full V4 SSM (drop=0.5, aux=0.5) -> 0.07", "#2563eb", "-", "o"),
        ("V4_B0_Plus_AntiShadow", "Full V4 Transformer -> 0.08", "#0f766e", "-", "D"),
    ]
    for name, label, col, ls, mk in gates:
        p = small_dir / f"{name}.json"
        if not p.exists():
            continue
        d = load_json(p)
        xs = [0 if h["step"] == 1 else h["step"] for h in d["history"]]
        ys = [h["prior_gate_mean"] for h in d["history"]]
        ax2.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.0)

    ax2.set_title("(b) Single-Factor Prior Gate Trajectory (Breaking the Crutch)")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel(r"Mean Learned Prior Gate $\lambda$")
    ax2.set_ylim(-0.03, 1.05)
    ax2.legend(loc="center right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_v4_anti_shadowing")


def plot_fig2_pareto_and_prior_sweep(base_dir: Path, small_dir: Path, sweep_path: Path, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Panel (a): Prior Size Compression Sweep (41x smaller!)
    sweep = load_json(sweep_path)
    sizes = [r["deployed_size_mb"] for r in sweep]
    tests = [r["test_bpb"] for r in sweep]
    ax1.plot(sizes, tests, color="#2563eb", marker="o", linewidth=2.2, markersize=7)
    ax1.set_xscale("log")
    for r in sweep:
        x, y = r["deployed_size_mb"], r["test_bpb"]
        if r["name"] == "compact_0.5MB":
            ax1.annotate(f"0.45 MB\n({y:.3f})", (x, y), xytext=(8, -4), textcoords="offset points", fontsize=8)
        elif r["name"] == "compact_1.4MB":
            ax1.scatter([x], [y], color="#dc2626", s=110, zorder=5, marker="*")
            ax1.annotate(f"V4 Default: 1.41 MB\n({y:.3f}, 41x smaller!)", (x, y), xytext=(10, 12),
                         textcoords="offset points", fontsize=8.2, fontweight="bold", color="#b91c1c",
                         arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0))
        elif r["name"] == "compact_2.3MB":
            ax1.annotate(f"2.34 MB\n({y:.3f})", (x, y), xytext=(-26, -26), textcoords="offset points", fontsize=8)
        elif r["name"] == "compact_3.8MB":
            ax1.annotate(f"3.61 MB\n({y:.3f})", (x, y), xytext=(8, 6), textcoords="offset points", fontsize=8)
        else:
            ax1.annotate(f"V3 Dense: 57.7 MB\n({y:.3f})", (x, y), xytext=(-92, 24), textcoords="offset points",
                         fontsize=8, color="#475569", arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9))
    ax1.set_xlim(0.32, 95)
    ax1.set_ylim(2.15, 2.70)
    ax1.set_title("(a) Order-1-Backed Sparse Prior Compression (Zero Neural Params)")
    ax1.set_xlabel("Total Deployed Prior Table Size (MB, log scale)")
    ax1.set_ylabel("5 MB enwik8 Test BPB (lower is better)")

    # Panel (b): Clean horizontal bar chart of base (~12M) Total Deployed Size vs Test BPB (zero label collisions!)
    order = [
        ("V4_B0_Plus_AntiShadow", "B0 + Anti-Shadow (23.6 MB)", "#0f766e"),
        ("V4_B0_Transformer", "B0 Transformer (21.9 MB)", "#64748b"),
        ("V4_Flat_BF16", "V4 Flat SSM (24.1 MB)", "#2563eb"),
        ("V4_B1_LinearSSM", "B1 Linear-SSM (22.4 MB)", "#334155"),
        ("V4_Dense4L_BF16", "V4 Dense-4L Iso-FLOP (16.7 MB)", "#7c3aed"),
        ("V4_MoD_NoDeltaT_BF16", "V4 Entropy-MoD BF16 (24.2 MB, 65%)", "#0284c7"),
        ("V4_MoD_NoDeltaT_BitNet", "V4 MoD 1.58-bit (4.41 MB TOTAL!)", "#dc2626"),
    ]
    labels, vals, cols = [], [], []
    for name, lbl, col in order:
        p = base_dir / f"{name}.json"
        if p.exists():
            d = load_json(p)
            labels.append(lbl)
            vals.append(d["test_bpb"])
            cols.append(col)

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=cols, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(1.48, 1.76)
    ax2.set_xlabel("5 MB enwik8 Test BPB (lower is better)")
    ax2.set_title("(b) Base (~12M) Honest Total-Size Comparison (Neural + Prior)")
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.004, bar.get_y() + bar.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=8.2, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_v4_total_pareto")


def plot_fig3_real_enwik8_heatmap(out_dir: Path) -> None:
    """Plot Causal Entropy-MoD routing on a REAL unmodified enwik8 test excerpt (no artificial 20-bit spike)."""
    splits = load_enwik8_splits(Path("data"), 90_000_000, 5_000_000, 5_000_000)
    pr_path = sorted(Path("data/prior_cache").glob("*o1backed*_full.pt"))[-1]
    prior = load_any_prior(pr_path, map_location="cpu")

    # Search for a clean, readable 85-byte printable ASCII + XML excerpt directly in splits.test
    raw_test = splits.test[:200_000].tobytes()
    idx = raw_test.find(b"<title>")
    if idx < 0:
        idx = 1000
    # Grab a natural 84-byte window starting at <title>
    excerpt = raw_test[idx : idx + 84]
    x = torch.tensor([list(excerpt)], dtype=torch.long)
    with torch.no_grad():
        _, ent, surp = prior(x)
        ef = prior.normalized_entropy_features(ent, surp)
        diff = 0.5 * ef[0, :, 0] + 0.5 * ef[0, :, 1]
        active = (diff > 0.0).numpy()
        active[0] = True
        surp_np = surp[0].numpy()

    chars = []
    for b in excerpt:
        if b == 10:
            chars.append("\\n")
        elif 32 <= b < 127:
            chars.append(chr(b))
        else:
            chars.append("·")

    act_pct = active.mean() * 100.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 3.7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    xs = np.arange(len(excerpt))
    bar_cols = ["#2563eb" if a else "#cbd5e1" for a in active]
    ax1.bar(xs, surp_np, color=bar_cols, width=0.78)
    ax1.set_ylabel(r"Surprise $S_t$ (bits)")
    ax1.set_title(f"Causal Entropy-MoD on Real enwik8 Test Slice (Blue = Deep 6-Layer [{act_pct:.1f}%], Gray = 2-Layer Bypass)")
    ax1.set_ylim(0, max(10.5, float(surp_np.max()) * 1.12))

    depths = np.where(active, 6, 2)
    ax2.step(xs, depths, where="mid", color="#0f172a", linewidth=1.4)
    ax2.fill_between(xs, 1, depths, step="mid", color="#bfdbfe", alpha=0.55)
    ax2.set_ylabel("Depth")
    ax2.set_yticks([2, 6])
    ax2.set_ylim(1, 7.2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(chars, fontsize=6.4, family="monospace")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_v4_entropy_mod_real")


def plot_fig4_longctx_and_compression(longctx_path: Path, comp_path: Path, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Panel (a): O(1) State Memory vs O(N) Transformer KV-Cache
    lc = load_json(longctx_path)
    styles = [
        ("V4_B0_Transformer", "RoPE Transformer KV-Cache: O(N)", "#dc2626", "-", "o"),
        ("V4_Flat_BF16", "V4 Flat SSM State: O(1) = 0.576 MB", "#2563eb", "--", "s"),
        ("V4_MoD_BF16", "V4 Entropy-MoD State: O(1) = 0.576 MB", "#0f766e", ":", "D"),
    ]
    for name, label, col, ls, mk in styles:
        pts = lc[name]
        xs = [p["seq_len"] for p in pts]
        ys = [p["state_kv_mb"] for p in pts]
        ax1.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([512, 1024, 2048, 4096, 8192, 16384])
    ax1.set_xticklabels(["512", "1K", "2K", "4K", "8K", "16K"])
    ax1.annotate("250x smaller\nat L=16K!", xy=(16384, 0.576), xytext=(3200, 3.5),
                 fontsize=8.8, fontweight="bold", color="#0f766e",
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.2))
    ax1.set_title("(a) Inference State / KV-Cache Memory (base 12M, RTX 5070)")
    ax1.set_xlabel("Autoregressive Sequence Length (bytes)")
    ax1.set_ylabel("State / KV-Cache Memory (MB, log)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Fair Multi-Packet Lossless Compression (mean +- std BPB)
    comp = load_json(comp_path)
    pkts = comp["packets_bpb_mean_std"]
    order = [
        ("bzip2_9", "bzip2 -9 (cold)", "#94a3b8"),
        ("lzma9", "lzma -9 (cold)", "#94a3b8"),
        ("gzip9", "gzip -9 (cold)", "#64748b"),
        ("zstd19_dict110KB", "zstd -19 (110KB 90M dict)", "#d97706"),
        ("zstd19_dict1.4MB", "zstd -19 (1.4MB 90M dict)", "#ea580c"),
        ("Pure_Compact_Prior", "Pure 1.41MB Prior + AC", "#7c3aed"),
        ("V4_MoD_NoDeltaT_BitNet", "V4 MoD 1.58b (4.41MB total)", "#dc2626"),
        ("V4_B1_LinearSSM", "V4 B1 LinearSSM (22.4MB)", "#2563eb"),
        ("V4_B0_Transformer", "V4 B0 Transformer (21.9MB)", "#334155"),
        ("V4_B0_Plus_AntiShadow", "V4 B0 + Anti-Shadow (23.6MB)", "#0f766e"),
    ]
    labels, means, stds, cols = [], [], [], []
    for k, lbl, col in order:
        if k in pkts:
            labels.append(lbl)
            means.append(pkts[k]["mean_bpb"])
            stds.append(pkts[k]["std_bpb"])
            cols.append(col)

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, means, xerr=stds, capsize=2.5, color=cols, height=0.65, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(means) + max(stds) + 1.1)
    ax2.set_xlabel(f"Bit-Exact Lossless BPB across {comp['n_packets']}x1 KB Test Packets ↓")
    ax2.set_title("(b) Fair Multi-Packet Lossless Compression (vs zstd --train)")
    for bar, m, s in zip(bars, means, stds):
        ax2.text(m + s + 0.08, bar.get_y() + bar.get_height() / 2.0, f"{m:.2f}", va="center", fontsize=7.8, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_v4_longctx_and_compression")


def main() -> None:
    out_dir = Path("paper/figures_v4")
    plot_fig1_anti_shadowing(Path("results/v4_small6_main"), out_dir)
    plot_fig2_pareto_and_prior_sweep(
        Path("results/v4_base_flagship"),
        Path("results/v4_small6_main"),
        Path("results/v4_prior_sweep/prior_size_sweep.json"),
        out_dir,
    )
    plot_fig3_real_enwik8_heatmap(out_dir)
    comp_path = Path("results/v4_compression/compression_v4_fair.json")
    longctx_path = Path("results/v4_longctx/longctx_v4_base.json")
    if comp_path.exists() and longctx_path.exists():
        plot_fig4_longctx_and_compression(longctx_path, comp_path, out_dir)
    else:
        print("[fig] Waiting for compression_v4_fair.json before rendering fig4.")


if __name__ == "__main__":
    main()
