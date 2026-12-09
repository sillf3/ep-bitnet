"""EP-BitNet v5-Hippocampus Phase 2 Master Runner (Colab Pro L4 24 GB / A100 Overnight Suite).

Designed for unattended overnight execution with full Google Drive checkpointing & auto-resume:
  - Part 1 (mqar)    : Fair Byte-MQAR + 50% Overwrite + 2x/4x/8x Length Extrapolation (incl. Conv-Transformer!)
  - Part 2 (small6)  : 2x2 Orthogonal Factor Decomposition + Cross-Architecture Universality (7 models, 1600 steps)
  - Part 3 (base)    : 12M Flagship Suite (4 models, 2000 steps) + Zero-Shot OOD + 2 KB Bit-Exact 32-bit AC vs zstd
  - Part 4 (longctx) : O(1) State Memory & Streaming Latency Audit (L = 512 -> 16,384) on 12M base models

Usage:
  python run_v5_phase2_colab.py --out-dir /content/drive/MyDrive/ep_bitnet_v5_phase2 --data-dir /content/drive/MyDrive/ep_bitnet_v5_phase2/data_cache
  python run_v5_phase2_colab.py --smoke --out-dir results/v5_phase2_smoke
"""

from __future__ import annotations

import argparse
import bz2
import gc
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

from run_v5_enwik8_ood_bench import (
    evaluate_online_episodic_only_bpb,
    evaluate_static_prior_only_bpb,
    evaluate_stream_bpb,
)
from run_v5_mqar_bench import evaluate_mqar, generate_mqar_batch
from src.bitlinear import model_size_report
from src.compress import compress_and_verify_lossless, compress_prior_only_lossless
from src.data import load_enwik8_splits
from src.hippocampus import OnlineEpisodicPrior
from src.model import EPBitNetModel, ModelConfig, get_v4_configs, get_v5_configs
from src.prior import build_or_load_compact_oof_priors
from src.train import TrainConfig, cosine_lr, make_amp_ctx, resolve_amp, set_seed, train_and_evaluate

LN2 = math.log(2.0)


def load_rich_ood_corpora(root: Path, enwik8_test: np.ndarray) -> Dict[str, bytes]:
    """Load strictly public, self-contained OOD test streams directly from the repository."""
    py_files = [root / "src" / "backbone.py", root / "src" / "prior.py", root / "src" / "model.py", root / "src" / "hippocampus.py"]
    py_bytes = b"\n".join(p.read_bytes() for p in py_files if p.exists())

    json_files = sorted((root / "results" / "v4_small6_main").glob("*.json"))
    if not json_files:
        json_files = sorted((root / "results" / "v5_phase1_enwik8_ood").glob("*.json"))
    json_bytes = b"\n".join(p.read_bytes() for p in json_files)

    zh_files = [root / "results" / "V4_MASTER_REPORT.md", root / "results" / "V5_PHASE1_REPORT.md"]
    zh_bytes = b"\n".join(p.read_bytes() for p in zh_files if p.exists())
    if len(zh_bytes) < 4096:
        zh_bytes = "电子科技大学信息与通信工程学院海马体互补学习系统测试语料。".encode("utf-8") * 200

    tex_file = root / "paper" / "main.tex"
    tex_bytes = tex_file.read_bytes() if tex_file.exists() else py_bytes[:20_000]

    return {
        "enwik8_in": enwik8_test[:100_000].tobytes(),
        "python_code": py_bytes,
        "json_logs": json_bytes,
        "chinese_utf8": zh_bytes,
        "latex_paper": tex_bytes,
    }


def _eval_stream_with_tau(
    model: EPBitNetModel,
    prior,
    raw_bytes: bytes,
    device: torch.device,
    seq_len: int,
    amp_dtype: torch.dtype | None,
) -> Dict[str, float]:
    from src.train import evaluate_bpb

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    eff_len = min(seq_len, len(arr) - 1)
    if eff_len < 64:
        return {"bpb": float("nan"), "prior_gate_mean": 0.0, "episodic_gate_mean": 0.0, "ood_tau_mean": 0.0}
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
        "prior_gate_mean": round(float(res["prior_gate_mean"]), 4),
        "episodic_gate_mean": round(float(res.get("episodic_gate_mean", 0.0)), 4),
        "ood_tau_mean": round(float(res.get("ood_tau_mean", 0.0)), 4),
    }


# ---------------------------------------------------------------------------
# Part 1: Fair Byte-MQAR (including Conv-Transformer!) + 2x/4x/8x Extrap
# ---------------------------------------------------------------------------

def run_part1_fair_mqar(out_dir: Path, device: torch.device, smoke: bool = False) -> Dict:
    p1_dir = out_dir / "part1_mqar"
    p1_dir.mkdir(parents=True, exist_ok=True)
    res_path = p1_dir / "mqar_phase2_results.json"
    if res_path.exists() and not smoke:
        print(f"[RESUME] Part 1 (MQAR) already complete: {res_path}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    amp_dtype, _ = resolve_amp(device, "auto")
    steps = 12 if smoke else 1000
    batch_size = 16 if smoke else 64
    seq_len = 256
    n_pairs = 24
    base_lr = 2.5e-3
    dm, nl, nh = (64, 2, 4) if smoke else (192, 4, 4)

    cfgs = {
        "V4_B0_Transformer": ModelConfig(
            name="V4_B0_Transformer", backbone_type="transformer", use_bitlinear=False, use_short_conv=False,
            chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
            d_model=dm, n_layers=nl, n_heads=nh, ffn_mult=2.84, max_seq_len=256,
        ),
        "V5_B0_ConvTransformer": ModelConfig(
            name="V5_B0_ConvTransformer", backbone_type="transformer", use_bitlinear=False, use_short_conv=True,
            chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
            d_model=dm, n_layers=nl, n_heads=nh, ffn_mult=2.84, max_seq_len=256,
        ),
        "V4_B1_LinearSSM": ModelConfig(
            name="V4_B1_LinearSSM", backbone_type="linear_ssm", use_bitlinear=False, single_norm=True,
            chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
            d_model=dm, n_layers=nl, n_heads=nh,
        ),
        "V5_DeltaSSM_Pure": ModelConfig(
            name="V5_DeltaSSM_Pure", backbone_type="delta_ssm", use_bitlinear=False, single_norm=True,
            chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
            delta_chunk_size=64, d_model=dm, n_layers=nl, n_heads=nh,
        ),
        "V5_Hippocampus_BF16": ModelConfig(
            name="V5_Hippocampus_BF16", backbone_type="delta_ssm", use_bitlinear=False, single_norm=True,
            chunk_mode="none", use_static_prior=False, use_prior_residual=False, aux_neural_loss_weight=0.3,
            use_entropy_film=True, use_episodic_prior=True, episodic_window=2048, use_episodic_residual=True,
            episodic_dropout=0.5, episodic_gate_init_bias=-2.0, delta_chunk_size=64, d_model=dm, n_layers=nl, n_heads=nh,
        ),
        "V5_Hippocampus_BitNet": ModelConfig(
            name="V5_Hippocampus_BitNet", backbone_type="delta_ssm", use_bitlinear=True, single_norm=True,
            chunk_mode="none", use_static_prior=False, use_prior_residual=False, aux_neural_loss_weight=0.3,
            use_entropy_film=True, use_episodic_prior=True, episodic_window=2048, use_episodic_residual=True,
            episodic_dropout=0.5, episodic_gate_init_bias=-2.0, delta_chunk_size=64, d_model=dm, n_layers=nl, n_heads=nh,
        ),
    }

    print(f"\n{'='*80}\n[PART 1] Fair Byte-MQAR + 50% Overwrite + 2x/4x/8x Extrap (steps={steps})\n{'='*80}", flush=True)
    all_res: Dict[str, dict] = {}
    for name, cfg in cfgs.items():
        per_model_json = p1_dir / f"{name}.json"
        if per_model_json.exists() and not smoke:
            print(f"  [RESUME] Loaded {name} from {per_model_json}", flush=True)
            all_res[name] = json.loads(per_model_json.read_text(encoding="utf-8"))
            continue

        set_seed(42)
        rng = np.random.default_rng(42)
        model = EPBitNetModel(cfg).to(device)
        sz = model_size_report(model)
        lr_use = base_lr * (1.25 if cfg.use_bitlinear else 1.0)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr_use, betas=(0.9, 0.95), weight_decay=0.01, fused=(device.type == "cuda")
        )
        amp_ctx = make_amp_ctx(device, amp_dtype)

        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            model.train()
            lr_now = cosine_lr(step - 1, steps, lr_use, lr_use * 0.05, warmup=min(60, steps // 4))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            x, y, val_mask = generate_mqar_batch(batch_size, seq_len, n_pairs, rng, device, verbatim=False, overwrite_frac=0.25)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, _ = model(x, prior=None)
                q_loss = F.cross_entropy(logits[val_mask].float(), y[val_mask])
                bg_loss = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1))
                loss = q_loss + 0.05 * bg_loss
                if cfg.aux_neural_loss_weight > 0.0 and getattr(model, "_last_neural_logits", None) is not None:
                    aux_q = F.cross_entropy(model._last_neural_logits[val_mask].float(), y[val_mask])
                    loss = loss + cfg.aux_neural_loss_weight * aux_q
                    model._last_neural_logits = None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if not smoke and step in (250, 500, 750, steps):
                ev = evaluate_mqar(model, 256, n_pairs, 8, 32, device, amp_dtype, seed=777)
                print(f"  [{name:22s}] step {step:4d}/{steps} | L=256 acc={ev['acc']:6.2f}% | bpb={ev['val_bpb']:.3f}", flush=True)

        elapsed = time.perf_counter() - t0
        nb = 2 if smoke else 12
        r256 = evaluate_mqar(model, 256, n_pairs, nb, 16 if smoke else 32, device, amp_dtype, seed=1001)
        r_ov = evaluate_mqar(model, 256, n_pairs, nb, 16 if smoke else 32, device, amp_dtype, seed=1005, overwrite_frac=0.50)
        r512 = evaluate_mqar(model, 512, n_pairs, nb, 8 if smoke else 16, device, amp_dtype, seed=1002)
        r1024 = evaluate_mqar(model, 1024, n_pairs, max(2, nb // 2), 4 if smoke else 8, device, amp_dtype, seed=1003)
        r2048 = evaluate_mqar(model, 2048, n_pairs, max(2, nb // 3), 2 if smoke else 4, device, amp_dtype, seed=1006)

        rec = {
            "params_m": sz["total_params_m"],
            "packed_mb": sz["packed_size_mb"],
            "train_s": round(elapsed, 1),
            "L256": r256,
            "Overwrite50": r_ov,
            "L512_2x": r512,
            "L1024_4x": r1024,
            "L2048_8x": r2048,
        }
        all_res[name] = rec
        per_model_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"==> DONE {name:22s} ({elapsed:4.1f}s, {sz['packed_size_mb']:.2f} MB) | "
            f"256={r256['acc']:5.1f}% | Ov50={r_ov['acc']:5.1f}% | 512={r512['acc']:5.1f}% | "
            f"1024={r1024['acc']:5.1f}% | 2048={r2048['acc']:5.1f}%",
            flush=True,
        )
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    return all_res


# ---------------------------------------------------------------------------
# Part 2 & Part 3: Full 90 MB enwik8 Suites + Zero-Shot OOD + Bit-Exact AC
# ---------------------------------------------------------------------------

def run_enwik8_suite_and_ood(
    suite_name: str,
    scale: str,
    cfg_names: List[str],
    steps: int,
    batch_size: int,
    grad_accum: int,
    out_dir: Path,
    splits,
    prior_a,
    prior_b,
    prior_full,
    ood_streams: Dict[str, bytes],
    device: torch.device,
    run_ac_for: List[str],
    smoke: bool = False,
    use_triton: bool = False,
) -> Dict:
    s_dir = out_dir / suite_name
    s_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype, _ = resolve_amp(device, "auto")

    v4_c = get_v4_configs(scale=scale)
    v5_c = get_v5_configs(scale=scale)
    all_c = {**v4_c, **v5_c}

    tcfg = TrainConfig(
        steps=5 if smoke else steps,
        batch_size=8 if smoke else batch_size,
        grad_accum=1 if smoke else grad_accum,
        seq_len=128 if smoke else 512,
        lr=1.5e-3,
        bitlinear_lr_mult=1.25,
        warmup_steps=2 if smoke else 100,
        eval_every=5 if smoke else 400,
        eval_batches=2 if smoke else 0,     # Full 5 MB Val / 5 MB Test!
        mid_eval_batches=2 if smoke else 48,
        save_every=5 if smoke else 400,     # Crash-proof Drive checkpoint every 400 steps!
        resume=not smoke,
        save_best=True,
        seed=42,
        amp_mode="auto",
        use_triton=use_triton,
    )

    print(f"\n{'='*80}\n[{suite_name.upper()}] scale={scale} | models={len(cfg_names)} | steps={tcfg.steps} | bs={tcfg.batch_size}x{tcfg.grad_accum}\n{'='*80}", flush=True)
    train_results: Dict[str, dict] = {}
    for name in cfg_names:
        cfg = all_c[name]
        cfg.delta_chunk_size = 64
        if smoke:
            cfg.d_model = 64
            cfg.n_layers = 4
            cfg.n_heads = 4
        res = train_and_evaluate(
            model_cfg=cfg,
            train_cfg=tcfg,
            splits=splits,
            prior_for_a=prior_a,
            prior_for_b=prior_b,
            prior_full=prior_full,
            device=device,
            out_dir=s_dir,
        )
        train_results[name] = {
            "total_deployed_mb": res["size"]["total_deployed_mb"],
            "packed_size_mb": res["size"]["packed_size_mb"],
            "prior_deployed_mb": res["size"]["prior_deployed_mb"],
            "val_bpb": round(res["best_val_bpb"], 4),
            "test_bpb": round(res["test_bpb"], 4),
            "peak_vram_mb": res["peak_vram_mb"],
            "train_time_s": res["total_train_time_s"],
        }

    # --- Zero-Shot OOD Streaming Evaluation (L=2048 continuous; L=512 fair for Transformer) ---
    epi_standalone = OnlineEpisodicPrior(window=2048, decay=0.998).to(device)
    ood_eval: Dict[str, dict] = {
        "zero_neural_baselines": {
            "Static_Prior_1.41MB": {
                dom: {"bpb": evaluate_static_prior_only_bpb(prior_full, raw, device, seq_len=(256 if smoke else 2048))}
                for dom, raw in ood_streams.items()
            },
            "Online_Episodic_90KB": {
                dom: {"bpb": evaluate_online_episodic_only_bpb(epi_standalone, raw, device, seq_len=(256 if smoke else 2048))}
                for dom, raw in ood_streams.items()
            },
        },
        "models": {},
        "lossless_ac_2kb": {},
    }

    ac_len = 128 if smoke else 2048
    cctx = zstd.ZstdCompressor(level=19)
    slices_ac: Dict[str, bytes] = {}
    if run_ac_for:
        for dom, raw in ood_streams.items():
            sl = raw[:ac_len]
            slices_ac[dom] = sl
            ood_eval["lossless_ac_2kb"][dom] = {
                "raw_bytes": len(sl),
                "gzip_9_bpb": round(len(zlib.compress(sl, level=9)) * 8.0 / len(sl), 4),
                "bzip2_9_bpb": round(len(bz2.compress(sl, compresslevel=9)) * 8.0 / len(sl), 4),
                "zstd_19_bpb": round(len(cctx.compress(sl)) * 8.0 / len(sl), 4),
                "Static_Prior_AC_bpb": compress_prior_only_lossless(prior_full, sl, device)["bpb"],
                "Online_Episodic_AC_bpb": compress_prior_only_lossless(epi_standalone, sl, device)["bpb"],
                "models": {},
            }

    for name in cfg_names:
        ckpt_path = s_dir / f"{name}_best.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m_cfg = ModelConfig(**ckpt["model_cfg"])
        model = EPBitNetModel(m_cfg).to(device).eval()
        model.load_state_dict(ckpt["model_state_dict"])
        pr = prior_full if model.needs_prior() else None
        eval_L = (128 if smoke else 512) if m_cfg.backbone_type == "transformer" else (256 if smoke else 2048)

        ood_eval["models"][name] = {}
        for dom, raw in ood_streams.items():
            raw_use = raw[:4096] if smoke else raw
            ood_eval["models"][name][dom] = _eval_stream_with_tau(model, pr, raw_use, device, seq_len=eval_L, amp_dtype=amp_dtype)

        if name in run_ac_for:
            for dom, sl in slices_ac.items():
                ac = compress_and_verify_lossless(
                    model, pr, sl, device, max_stream_len=((128 if smoke else 512) if m_cfg.backbone_type == "transformer" else None)
                )
                assert ac["exact_lossless"], f"Bit-exact AC failed for {name} on {dom}!"
                ood_eval["lossless_ac_2kb"][dom]["models"][name] = {
                    "bytes": ac["ep_bitnet_bytes"],
                    "bpb": ac["ep_bitnet_bpb"],
                    "exact_lossless": True,
                }

        d = ood_eval["models"][name]
        print(
            f"  [OOD:{suite_name}] {name:28s} | en={d['enwik8_in']['bpb']:.4f} | py={d['python_code']['bpb']:.4f} | "
            f"json={d['json_logs']['bpb']:.4f} | zh={d['chinese_utf8']['bpb']:.4f} | tex={d['latex_paper']['bpb']:.4f} | "
            f"tau(en->json)={d['enwik8_in']['ood_tau_mean']:.2f}->{d['json_logs']['ood_tau_mean']:.2f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {"train": train_results, "ood": ood_eval}
    (s_dir / f"{suite_name}_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Part 4: Long-Context O(1) Memory & Latency Audit (L = 512 -> 16,384)
# ---------------------------------------------------------------------------

def _measure_state_bytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_measure_state_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_measure_state_bytes(v) for v in obj)
    return 0


@torch.no_grad()
def run_part4_longctx(out_dir: Path, prior_full, device: torch.device, smoke: bool = False) -> Dict:
    p4_dir = out_dir / "part4_longctx"
    p4_dir.mkdir(parents=True, exist_ok=True)
    res_path = p4_dir / "longctx_v5_base.json"
    if res_path.exists() and not smoke:
        print(f"[RESUME] Part 4 (LongCtx) already complete: {res_path}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    lengths = [64, 128] if smoke else [512, 2048, 8192, 16384]
    v5_base = get_v5_configs(scale="base")
    specs = ["V5_Transformer_Episodic_BF16", "V5_Hippocampus_OOD_BF16", "V5_Hippocampus_OOD_BitNet"]

    print(f"\n{'='*80}\n[PART 4] Long-Context O(1) Streaming Memory & Latency Audit (L={lengths})\n{'='*80}", flush=True)
    report: Dict[str, dict] = {}
    for name in specs:
        cfg = v5_base[name]
        if smoke:
            cfg.d_model, cfg.n_layers, cfg.n_heads = 64, 4, 4
        model = EPBitNetModel(cfg).to(device).eval()
        pr = prior_full if model.needs_prior() else None
        report[name] = {}

        for L in lengths:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            st = model.init_inference_state(1, device, torch.float32, prior=pr)
            seq = torch.randint(0, 256, (L,), dtype=torch.long, device=device)

            # Warmup 4 bytes then time full stream
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for t in range(L):
                _, st = model.forward_step(seq[t : t + 1], st, prior=pr)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            state_mb = _measure_state_bytes(st) / (1024.0 * 1024.0)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            ms_per_b = 1000.0 * dt / L
            report[name][str(L)] = {
                "state_mb": round(state_mb, 4),
                "peak_vram_mb": round(peak_mb, 1),
                "ms_per_byte": round(ms_per_b, 3),
            }
            print(f"  [{name:28s}] L={L:5d} | state={state_mb:7.3f} MB | peak_vram={peak_mb:6.1f} MB | {ms_per_b:.2f} ms/B", flush=True)
            del st

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Unified Master Markdown Writer
# ---------------------------------------------------------------------------

def write_master_markdown(out_dir: Path, p1: Dict | None, p2: Dict | None, p3: Dict | None, p4: Dict | None) -> None:
    md: List[str] = ["# EP-BitNet v5-Hippocampus Phase 2 Master Results (Colab L4/A100)", ""]

    if p1:
        md += [
            "## Part 1: Fair Byte-MQAR + 50% Overwrite + 2x/4x/8x Extrapolation (`L_train=256`, `K=24`)",
            "| Model | Packed MB | `L=256` | `Overwrite 50%` | `2x (L=512)` | `4x (L=1024)` | `8x (L=2048)` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, r in p1.items():
            md.append(
                f"| `{k}` | {r['packed_mb']:.2f} | **{r['L256']['acc']:.1f}%** | **{r['Overwrite50']['acc']:.1f}%** | "
                f"**{r['L512_2x']['acc']:.1f}%** | **{r['L1024_4x']['acc']:.1f}%** | **{r['L2048_8x']['acc']:.1f}%** |"
            )
        md.append("")

    for label, p in (("Part 2: small6 (5.5M, 1600 steps) 2x2 Orthogonal Ablation", p2), ("Part 3: base (12M, 2000 steps) Flagship Suite", p3)):
        if not p:
            continue
        md += [
            f"## {label}",
            "### Full 5 MB `enwik8` Test & Zero-Shot OOD BPB (`L=2048` continuous; `L=512` fair for Transformer)",
            "| Model | Total Size | Val (5MB) | **Test (5MB)** | Python (OOD) | JSON (OOD) | Chinese (OOD) | LaTeX (OOD) | `tau` (en→json) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for k, tr in p["train"].items():
            od = p["ood"]["models"][k]
            md.append(
                f"| `{k}` | {tr['total_deployed_mb']:.2f} MB | {tr['val_bpb']:.4f} | **{tr['test_bpb']:.4f}** | "
                f"**{od['python_code']['bpb']:.4f}** | **{od['json_logs']['bpb']:.4f}** | "
                f"**{od['chinese_utf8']['bpb']:.4f}** | **{od['latex_paper']['bpb']:.4f}** | "
                f"`{od['enwik8_in']['ood_tau_mean']:.2f}->{od['json_logs']['ood_tau_mean']:.2f}` |"
            )
        md.append("")
        ac_tbl = p["ood"].get("lossless_ac_2kb", {})
        if ac_tbl:
            md += [
                "### Bit-Exact 32-Bit Streaming Arithmetic Compression (2 KB Contiguous Slice, 100% Lossless Verified)",
                "| Domain | `gzip -9` | `bzip2 -9` | `zstd -19` | `Static 1.4MB` | `Episodic 90KB` | " + " | ".join(f"`{m}`" for m in next(iter(ac_tbl.values()))["models"].keys()) + " |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in next(iter(ac_tbl.values()))["models"].keys()) + " |",
            ]
            for dom, ac_d in ac_tbl.items():
                m_cols = " | ".join(f"**{v['bpb']:.3f}**" for v in ac_d["models"].values())
                md.append(
                    f"| `{dom}` | {ac_d['gzip_9_bpb']:.3f} | {ac_d['bzip2_9_bpb']:.3f} | {ac_d['zstd_19_bpb']:.3f} | "
                    f"{ac_d['Static_Prior_AC_bpb']:.3f} | {ac_d['Online_Episodic_AC_bpb']:.3f} | {m_cols} |"
                )
            md.append("")

    if p4:
        md += [
            "## Part 4: Long-Context O(1) Streaming State Memory Audit (`base` 12M)",
            "| Model | `L=512` State | `L=2048` State | `L=8192` State | `L=16384` State |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for k, d in p4.items():
            cols = [f"{d[str(L)]['state_mb']:.3f} MB" if str(L) in d else "—" for L in (512, 2048, 8192, 16384)]
            md.append(f"| `{k}` | " + " | ".join(cols) + " |")
        md.append("")

    summary_path = out_dir / "V5_PHASE2_MASTER_SUMMARY.md"
    summary_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[SAVED MASTER SUMMARY] {summary_path}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet v5-Hippocampus Phase 2 Colab L4/A100 Suite")
    parser.add_argument("--out-dir", type=str, default="results/v5_phase2_colab")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--parts", type=str, default="mqar,small6,base,longctx")
    parser.add_argument("--smoke", action="store_true", help="Run tiny 5-step smoke test of all 4 parts.")
    parser.add_argument("--use-triton", action="store_true", help="Enable GPU Triton G2 kernels (2.3x-3.5x faster, -38% VRAM).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"=== EP-BitNet v5-Hippocampus Phase 2 ===\nGPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | out_dir={out_dir} | parts={sorted(parts)} | smoke={args.smoke}", flush=True)

    p1 = p2 = p3 = p4 = None
    if "mqar" in parts:
        p1 = run_part1_fair_mqar(out_dir, device, smoke=args.smoke)

    if parts & {"small6", "base", "longctx"}:
        splits = load_enwik8_splits(data_dir, train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
        prior_a, prior_b, prior_full = build_or_load_compact_oof_priors(
            train_data=splits.train,
            fold_split_idx=splits.fold_split_idx,
            cache_dir=data_dir / "prior_cache",
            tag="enwik8_90m",
            max_k2=8192,
            max_k3=16384,
            max_k4=16384,
            top_k=12,
        )
        prior_a, prior_b, prior_full = prior_a.to(device), prior_b.to(device), prior_full.to(device)
        ood_streams = load_rich_ood_corpora(root, splits.test)

        if "small6" in parts:
            small6_models = [
                "V4_Flat_BF16",
                "V5_GLA_Episodic_BF16",
                "V5_Delta_Flat_BF16",
                "V5_Hippocampus_OOD_BF16",
                "V5_Hippocampus_OOD_BitNet",
                "V5_Transformer_Episodic_BF16",
                "V5_Abl_NoSurpriseGate_BF16",
            ]
            p2 = run_enwik8_suite_and_ood(
                suite_name="part2_small6_ablation",
                scale="small6",
                cfg_names=small6_models,
                steps=1600,
                batch_size=32,
                grad_accum=1,
                out_dir=out_dir,
                splits=splits,
                prior_a=prior_a,
                prior_b=prior_b,
                prior_full=prior_full,
                ood_streams=ood_streams,
                device=device,
                run_ac_for=[],
                smoke=args.smoke,
                use_triton=args.use_triton,
            )

        if "base" in parts:
            # Auto-tune batch size to GPU VRAM while keeping exact effective batch size = 32!
            base_bs, base_ga = (32, 1) if vram_gb >= 18.0 else (16, 2)
            base_models = [
                "V5_Hippocampus_OOD_BF16",
                "V5_Hippocampus_OOD_BitNet",
                "V5_Transformer_Episodic_BF16",
                "V5_Delta_Flat_BF16",
            ]
            p3 = run_enwik8_suite_and_ood(
                suite_name="part3_base12m_flagship",
                scale="base",
                cfg_names=base_models,
                steps=2000,
                batch_size=base_bs,
                grad_accum=base_ga,
                out_dir=out_dir,
                splits=splits,
                prior_a=prior_a,
                prior_b=prior_b,
                prior_full=prior_full,
                ood_streams=ood_streams,
                device=device,
                run_ac_for=["V5_Hippocampus_OOD_BF16", "V5_Hippocampus_OOD_BitNet", "V5_Transformer_Episodic_BF16", "V5_Delta_Flat_BF16"],
                smoke=args.smoke,
                use_triton=args.use_triton,
            )

        if "longctx" in parts:
            p4 = run_part4_longctx(out_dir, prior_full, device, smoke=args.smoke)

    # Auto-load any previously completed parts so V5_PHASE2_MASTER_SUMMARY.md always combines all parts
    if p1 is None and (out_dir / "part1_mqar" / "mqar_phase2_results.json").exists():
        p1 = json.loads((out_dir / "part1_mqar" / "mqar_phase2_results.json").read_text(encoding="utf-8"))
    if p2 is None and (out_dir / "part2_small6_ablation" / "part2_small6_ablation_report.json").exists():
        p2 = json.loads((out_dir / "part2_small6_ablation" / "part2_small6_ablation_report.json").read_text(encoding="utf-8"))
    if p3 is None and (out_dir / "part3_base12m_flagship" / "part3_base12m_flagship_report.json").exists():
        p3 = json.loads((out_dir / "part3_base12m_flagship" / "part3_base12m_flagship_report.json").read_text(encoding="utf-8"))
    if p4 is None and (out_dir / "part4_longctx" / "longctx_v5_base.json").exists():
        p4 = json.loads((out_dir / "part4_longctx" / "longctx_v5_base.json").read_text(encoding="utf-8"))

    write_master_markdown(out_dir, p1, p2, p3, p4)
    print("=== ALL REQUESTED V5 PHASE 2 PARTS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
