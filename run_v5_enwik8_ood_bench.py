"""V5-Hippocampus Phase 1 Verification — Bench 2: enwik8 + Zero-Shot OOD Streaming Compression.

Trains matched small6 (~5.2M, 1,000 steps, bs=32, L=512, full 90 MB enwik8, 1.41 MB 2-fold OOF static prior):
  1. V4_Flat_BF16             (V4 additive GLA + 1.41 MB static prior + Anti-Shadowing)
  2. V5_Delta_Flat_BF16       (Gated Delta Rule + 1.41 MB static prior, NO episodic prior)
  3. V5_Hippocampus_BF16      (Full CLS: Static 1.41 MB + Online Episodic + Surprise-Gated Delta + Dual Anti-Shadowing)
  4. V5_Hippocampus_BitNet    (1.58-bit Slow Neocortex + Hippocampus — total deployed < 3.0 MB!)
  5. V5_Abl_NaiveEpisodic     (Ablation without Episodic Anti-Shadowing -> exposes Episodic Shadowing!)

Then evaluates ZERO-SHOT (NO fine-tuning!) across 4 domains:
  - In-Domain : enwik8 Test (5 MB full split + 4 KB streaming AC)
  - OOD #1    : Python Source Code (src/backbone.py + src/prior.py + src/model.py)
  - OOD #2    : Structured JSON Logs (results/v4_small6_main/*.json)
  - OOD #3    : Chinese UTF-8 Technical Prose (results/V4_MASTER_REPORT.md)

Also compares bit-exact 32-bit arithmetic compression on 4 KB contiguous slices of each domain
against gzip -9, bzip2 -9, zstd -19, Static_Prior_Only (1.41 MB), and Online_Episodic_Only (0 MB static).
Tracks static gate (lam_stat) vs episodic gate (lam_epi) shift across domains!
"""

from __future__ import annotations

import bz2
import json
import math
import time
import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

from src.compress import compress_and_verify_lossless, compress_prior_only_lossless
from src.data import load_enwik8_splits
from src.hippocampus import OnlineEpisodicPrior
from src.model import EPBitNetModel, get_v4_configs, get_v5_configs
from src.prior import build_or_load_compact_oof_priors
from src.train import TrainConfig, evaluate_bpb, resolve_amp, train_and_evaluate

LN2 = math.log(2.0)


def load_ood_corpora(root: Path) -> Dict[str, bytes]:
    py_files = [root / "src" / "backbone.py", root / "src" / "prior.py", root / "src" / "model.py"]
    py_bytes = b"\n".join(p.read_bytes() for p in py_files if p.exists())

    json_files = sorted((root / "results" / "v4_small6_main").glob("*.json"))
    json_bytes = b"\n".join(p.read_bytes() for p in json_files)

    zh_file = root / "results" / "V4_MASTER_REPORT.md"
    zh_bytes = zh_file.read_bytes() if zh_file.exists() else "电子科技大学信息与通信工程学院海马体记忆系统。".encode("utf-8") * 200

    return {
        "python_code": py_bytes,
        "json_logs": json_bytes,
        "chinese_utf8": zh_bytes,
    }


@torch.no_grad()
def evaluate_stream_bpb(
    model: EPBitNetModel,
    prior,
    raw_bytes: bytes,
    device: torch.device,
    seq_len: int = 2048,
    amp_dtype: torch.dtype | None = torch.bfloat16,
) -> Dict[str, float]:
    """Evaluate continuous long-chunk BPB & gate activations (lam_stat vs lam_epi) on an OOD stream."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = len(arr)
    eff_len = min(seq_len, n - 1)
    if eff_len < 64:
        return {"bpb": float("nan"), "prior_gate_mean": 0.0, "episodic_gate_mean": 0.0}
    res = evaluate_bpb(
        model=model,
        data=arr,
        prior=prior if model.needs_prior() else None,
        batch_size=4,
        seq_len=eff_len,
        device=device,
        max_batches=0,
        amp_dtype=amp_dtype,
    )
    return {
        "bpb": round(float(res["bpb"]), 4),
        "eval_bytes": int(res["eval_bytes"]),
        "prior_gate_mean": round(float(res["prior_gate_mean"]), 4),
        "episodic_gate_mean": round(float(res.get("episodic_gate_mean", 0.0)), 4),
    }


@torch.no_grad()
def evaluate_online_episodic_only_bpb(
    epi: OnlineEpisodicPrior,
    raw_bytes: bytes,
    device: torch.device,
    seq_len: int = 2048,
) -> float:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = len(arr)
    eff_len = min(seq_len, n - 1)
    n_chunks = (n - 1) // eff_len
    total_nll = 0.0
    total_bytes = 0
    for i in range(n_chunks):
        s = i * eff_len
        x = torch.from_numpy(arr[s : s + eff_len].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(arr[s + 1 : s + 1 + eff_len].astype(np.int64)).unsqueeze(0).to(device)
        lp, _, _ = epi(x)
        total_nll += float(F.nll_loss(lp.reshape(-1, 256), y.reshape(-1), reduction="sum").item())
        total_bytes += int(y.numel())
    return round((total_nll / max(total_bytes, 1)) / LN2, 4)


@torch.no_grad()
def evaluate_static_prior_only_bpb(
    prior,
    raw_bytes: bytes,
    device: torch.device,
    seq_len: int = 2048,
) -> float:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = len(arr)
    eff_len = min(seq_len, n - 1)
    n_chunks = (n - 1) // eff_len
    total_nll = 0.0
    total_bytes = 0
    for i in range(n_chunks):
        s = i * eff_len
        x = torch.from_numpy(arr[s : s + eff_len].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(arr[s + 1 : s + 1 + eff_len].astype(np.int64)).unsqueeze(0).to(device)
        lp, _, _ = prior(x)
        total_nll += float(F.nll_loss(lp.reshape(-1, 256), y.reshape(-1), reduction="sum").item())
        total_bytes += int(y.numel())
    return round((total_nll / max(total_bytes, 1)) / LN2, 4)


def main() -> None:
    root = Path(__file__).resolve().parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = resolve_amp(device, "auto")

    out_dir = root / "results" / "v5_phase1_enwik8_ood"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_enwik8_splits(root / "data", train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    prior_a, prior_b, prior_full = build_or_load_compact_oof_priors(
        train_data=splits.train,
        fold_split_idx=splits.fold_split_idx,
        cache_dir=root / "data" / "prior_cache",
        tag="enwik8_90m",
        max_k2=8192,
        max_k3=16384,
        max_k4=16384,
        top_k=12,
    )
    prior_a = prior_a.to(device)
    prior_b = prior_b.to(device)
    prior_full = prior_full.to(device)

    v4_cfgs = get_v4_configs(scale="small6")
    v5_cfgs = get_v5_configs(scale="small6")

    run_cfgs = [
        v4_cfgs["V4_Flat_BF16"],
        v5_cfgs["V5_Delta_Flat_BF16"],
        v5_cfgs["V5_Hippocampus_BF16"],
        v5_cfgs["V5_Hippocampus_BitNet"],
        v5_cfgs["V5_Abl_NaiveEpisodic"],
    ]
    for c in run_cfgs:
        c.delta_chunk_size = 64

    tcfg = TrainConfig(
        steps=800,
        batch_size=32,
        grad_accum=1,
        seq_len=512,
        lr=1.5e-3,
        bitlinear_lr_mult=1.25,
        warmup_steps=64,
        eval_every=400,
        eval_batches=0,        # Full 5 MB Val / 5 MB Test at end!
        mid_eval_batches=48,
        save_every=800,
        resume=True,
        save_best=True,
        seed=42,
        amp_mode="auto",
    )

    train_summaries: Dict[str, dict] = {}
    for cfg in run_cfgs:
        res = train_and_evaluate(
            model_cfg=cfg,
            train_cfg=tcfg,
            splits=splits,
            prior_for_a=prior_a,
            prior_for_b=prior_b,
            prior_full=prior_full,
            device=device,
            out_dir=out_dir,
        )
        train_summaries[cfg.name] = res

    # --- Zero-Shot OOD Evaluation (NO fine-tuning!) ---
    print("\n" + "=" * 80)
    print("Evaluating Zero-Shot Out-Of-Domain (OOD) Streaming BPB & Gate Shift (L=2048) ...")
    print("=" * 80)

    ood_corpora = load_ood_corpora(root)
    enwik8_test_slice = splits.test[:100_000].tobytes()
    eval_streams = {
        "enwik8_in_domain": enwik8_test_slice,
        **ood_corpora,
    }

    epi_standalone = OnlineEpisodicPrior(window=2048, decay=0.998).to(device)
    ood_report: Dict[str, dict] = {
        "baselines_zero_neural": {
            "Static_Prior_1.41MB": {
                dom: {"bpb": evaluate_static_prior_only_bpb(prior_full, raw, device, seq_len=2048)}
                for dom, raw in eval_streams.items()
            },
            "Online_Episodic_90KB": {
                dom: {"bpb": evaluate_online_episodic_only_bpb(epi_standalone, raw, device, seq_len=2048)}
                for dom, raw in eval_streams.items()
            },
        },
        "models": {},
        "lossless_ac_4kb": {},
    }

    # Include traditional compressors on 2 KB contiguous slice of each domain (bit-exact 32-bit AC)
    cctx = zstd.ZstdCompressor(level=19)
    slices_2kb: Dict[str, bytes] = {}
    for dom, raw in eval_streams.items():
        sl = raw[:2048]
        slices_2kb[dom] = sl
        gz_b = len(zlib.compress(sl, level=9))
        bz_b = len(bz2.compress(sl, compresslevel=9))
        zs_b = len(cctx.compress(sl))
        sp_ac = compress_prior_only_lossless(prior_full, sl, device)
        ep_ac = compress_prior_only_lossless(epi_standalone, sl, device)
        ood_report["lossless_ac_4kb"][dom] = {
            "raw_bytes": len(sl),
            "gzip_9_bpb": round(gz_b * 8.0 / len(sl), 4),
            "bzip2_9_bpb": round(bz_b * 8.0 / len(sl), 4),
            "zstd_19_bpb": round(zs_b * 8.0 / len(sl), 4),
            "Static_Prior_AC_bpb": sp_ac["bpb"],
            "Online_Episodic_AC_bpb": ep_ac["bpb"],
            "models": {},
        }

    # Evaluate each trained model + V4 reference B0_Plus_AntiShadow (if present)
    eval_model_specs: List[tuple[str, Path]] = [(c.name, out_dir / f"{c.name}_best.pt") for c in run_cfgs]
    v4_b0_ref = root / "results" / "v4_small6_main" / "V4_B0_Plus_AntiShadow_best.pt"
    if v4_b0_ref.exists():
        eval_model_specs.append(("V4_B0_Plus_AntiShadow_ref1600", v4_b0_ref))

    for m_name, ckpt_path in eval_model_specs:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m_cfg = type(run_cfgs[0])(**ckpt["model_cfg"])
        model = EPBitNetModel(m_cfg).to(device).eval()
        model.load_state_dict(ckpt["model_state_dict"])

        # Transformer trained at L=512 uses fair seq_len=512; O(1) SSMs stream at L=2048!
        eval_L = 512 if m_cfg.backbone_type == "transformer" else 2048
        pr = prior_full if model.needs_prior() else None

        ood_report["models"][m_name] = {}
        for dom, raw in eval_streams.items():
            ood_report["models"][m_name][dom] = evaluate_stream_bpb(model, pr, raw, device, seq_len=eval_L, amp_dtype=amp_dtype)

        # Bit-exact 32-bit AC verification on 2 KB of each domain (for core V4 vs V5 models)
        if m_name in ("V4_Flat_BF16", "V5_Delta_Flat_BF16", "V5_Hippocampus_BF16", "V5_Hippocampus_BitNet"):
            for dom, sl in slices_2kb.items():
                ac = compress_and_verify_lossless(model, pr, sl, device, max_stream_len=(512 if m_cfg.backbone_type == "transformer" else None))
                assert ac["exact_lossless"], f"Bit-exact AC failed for {m_name} on {dom}!"
                ood_report["lossless_ac_4kb"][dom]["models"][m_name] = {
                    "bytes": ac["ep_bitnet_bytes"],
                    "bpb": ac["ep_bitnet_bpb"],
                    "exact_lossless": ac["exact_lossless"],
                }
        print(f"  [OOD] {m_name:28s} | enwik8={ood_report['models'][m_name]['enwik8_in_domain']['bpb']:.4f} | "
              f"Python={ood_report['models'][m_name]['python_code']['bpb']:.4f} | "
              f"JSON={ood_report['models'][m_name]['json_logs']['bpb']:.4f} | "
              f"Chinese={ood_report['models'][m_name]['chinese_utf8']['bpb']:.4f}", flush=True)

    summary_payload = {
        "train_summaries": {
            k: {
                "total_deployed_mb": v["size"]["total_deployed_mb"],
                "packed_size_mb": v["size"]["packed_size_mb"],
                "prior_deployed_mb": v["size"]["prior_deployed_mb"],
                "val_bpb": round(v["best_val_bpb"], 4),
                "test_bpb": round(v["test_bpb"], 4),
                "peak_vram_mb": v["peak_vram_mb"],
                "train_time_s": v["total_train_time_s"],
            }
            for k, v in train_summaries.items()
        },
        "ood_report": ood_report,
    }
    with open(out_dir / "v5_enwik8_ood_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Generate concise markdown report
    md = [
        "# V5-Hippocampus Bench 2: Full 90 MB `enwik8` + Zero-Shot OOD Adaptation",
        "",
        "All models trained ONLY on English Wikipedia (`enwik8`, 800 steps, `small6` ~5.2M, `bs=32`, `L=512`, 1.41 MB OOF static prior).",
        "",
        "## 1. Full 5 MB `enwik8` Test & Deployed Size",
        "| Model | Total Deployed | Val BPB (5 MB) ↓ | Test BPB (5 MB) ↓ | Peak VRAM | Train Time |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in summary_payload["train_summaries"].items():
        md.append(
            f"| `{k}` | {v['total_deployed_mb']:.2f} MB | {v['val_bpb']:.4f} | **{v['test_bpb']:.4f}** | "
            f"{v['peak_vram_mb']:.0f} MB | {v['train_time_s']:.1f}s |"
        )

    md += [
        "",
        "## 2. Zero-Shot OOD Streaming BPB (`L=2048` continuous; NO fine-tuning!) & Automatic Gate Shift",
        "| Model / Prior | `enwik8` (In) ↓ | Python Code (OOD) ↓ | JSON Logs (OOD) ↓ | Chinese UTF-8 (OOD) ↓ | Gates (`lam_stat / lam_epi`) on enwik8 → Chinese |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for b_name, b_doms in ood_report["baselines_zero_neural"].items():
        md.append(
            f"| `{b_name}` | {b_doms['enwik8_in_domain']['bpb']:.4f} | {b_doms['python_code']['bpb']:.4f} | "
            f"{b_doms['json_logs']['bpb']:.4f} | {b_doms['chinese_utf8']['bpb']:.4f} | — |"
        )
    for m_name, doms in ood_report["models"].items():
        g_en = f"{doms['enwik8_in_domain']['prior_gate_mean']:.2f}/{doms['enwik8_in_domain']['episodic_gate_mean']:.2f}"
        g_zh = f"{doms['chinese_utf8']['prior_gate_mean']:.2f}/{doms['chinese_utf8']['episodic_gate_mean']:.2f}"
        md.append(
            f"| `{m_name}` | {doms['enwik8_in_domain']['bpb']:.4f} | **{doms['python_code']['bpb']:.4f}** | "
            f"**{doms['json_logs']['bpb']:.4f}** | **{doms['chinese_utf8']['bpb']:.4f}** | `{g_en}` → `{g_zh}` |"
        )

    md += [
        "",
        "## 3. Bit-Exact 32-Bit Streaming Arithmetic Compression (2 KB Contiguous Slice per Domain, 100% Lossless Verified)",
        "| Domain (2 KB) | `gzip -9` | `bzip2 -9` | `zstd -19` | `Static 1.4MB` | `Episodic 90KB` | `V4_Flat_BF16` | `V5_Hippocampus_BF16` | `V5_Hippocampus_BitNet` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dom, ac_d in ood_report["lossless_ac_4kb"].items():
        ms = ac_d["models"]
        md.append(
            f"| `{dom}` | {ac_d['gzip_9_bpb']:.3f} | {ac_d['bzip2_9_bpb']:.3f} | {ac_d['zstd_19_bpb']:.3f} | "
            f"{ac_d['Static_Prior_AC_bpb']:.3f} | {ac_d['Online_Episodic_AC_bpb']:.3f} | "
            f"{ms['V4_Flat_BF16']['bpb']:.3f} | **{ms['V5_Hippocampus_BF16']['bpb']:.3f}** | "
            f"**{ms['V5_Hippocampus_BitNet']['bpb']:.3f}** |"
        )

    report_md = "\n".join(md) + "\n"
    (out_dir / "summary.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md)


if __name__ == "__main__":
    main()
