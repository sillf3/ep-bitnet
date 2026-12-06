"""Experiment Suite 5 (V4): True O(1) Long-Context Memory & Latency Benchmark (Fixes P1-4).

Benchmarks autoregressive streaming inference (forward_step) on local RTX 5070 across
sequence lengths L in {512, 1024, 2048, 4096, 8192, 16384}:
  - V4_B0_Transformer (growing O(N) RoPE KV-cache)
  - V4_Flat_BF16      (constant O(1) Linear-SSM state)
  - V4_MoD_BF16       (constant O(1) Linear-SSM state + true inference middle-layer bypass)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data import load_enwik8_splits
from src.model import EPBitNetModel, get_v4_configs
from src.prior import load_any_prior


def _state_memory_bytes(state: dict) -> int:
    total = 0
    for bs in state["block_states"]:
        for v in bs.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return int(total)


@torch.no_grad()
def bench_streaming(model: EPBitNetModel, prior, seq: torch.Tensor, checkpoints: list[int], device: torch.device) -> list[dict]:
    model.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(dtype)

    # Warmup 32 steps
    st_w = model.init_inference_state(1, device, dtype, prior=prior)
    for t in range(32):
        _, st_w = model.forward_step(seq[:, t], st_w, prior=prior if model.needs_prior() else None)
    del st_w
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    max_L = max(checkpoints)
    st = model.init_inference_state(1, device, dtype, prior=prior)
    results = []
    window_start_t = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_win = time.perf_counter()

    cp_set = set(checkpoints)
    for t in range(max_L):
        _, st = model.forward_step(seq[:, t], st, prior=prior if model.needs_prior() else None)
        step_num = t + 1
        if step_num in cp_set:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t_win
            n_steps = step_num - window_start_t
            ms_per_byte = (dt / max(n_steps, 1)) * 1000.0
            state_mb = _state_memory_bytes(st) / (1024.0 ** 2)
            peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
            act_frac = (st["active_count"] / float(step_num)) if model.cfg.use_entropy_mod else 1.0
            results.append(
                {
                    "seq_len": step_num,
                    "state_kv_mb": round(state_mb, 3),
                    "peak_vram_mb": round(peak_vram_mb, 1),
                    "ms_per_byte": round(ms_per_byte, 3),
                    "bytes_per_sec": round(1000.0 / max(ms_per_byte, 1e-6), 1),
                    "mid_active_rate": round(act_frac, 4),
                }
            )
            print(
                f"  [{model.cfg.name:20s}] L={step_num:5d} | state/KV={state_mb:6.3f} MB | "
                f"peak_VRAM={peak_vram_mb:6.1f} MB | {ms_per_byte:.3f} ms/B | mid_act={act_frac*100:.1f}%",
                flush=True,
            )
            window_start_t = step_num
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_win = time.perf_counter()

    return results


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results/v4_longctx")
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_enwik8_splits(Path("data"), train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    # Locate compact prior
    prior_candidates = sorted(Path("data/prior_cache").glob("*o1backed*_full.pt"))
    assert prior_candidates, "Compact O1-backed prior not found! Run run_v4_prior_sweep.py first."
    prior = load_any_prior(prior_candidates[-1], map_location=device).to(device)

    checkpoints = [512, 1024, 2048, 4096, 8192, 16384]
    seq = torch.from_numpy(splits.test[: max(checkpoints)].astype(np.int64)).unsqueeze(0).to(device)

    cfgs = get_v4_configs("base")
    all_res = {}
    for name in ("V4_B0_Transformer", "V4_Flat_BF16", "V4_MoD_BF16"):
        print(f"\n=== Long-Context Streaming Benchmark: {name} (base ~12M) ===", flush=True)
        model = EPBitNetModel(cfgs[name]).to(device)
        all_res[name] = bench_streaming(model, prior if model.needs_prior() else None, seq, checkpoints, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(out_dir / "longctx_v4_base.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved long-context benchmark -> {out_dir / 'longctx_v4_base.json'}", flush=True)


if __name__ == "__main__":
    main()
