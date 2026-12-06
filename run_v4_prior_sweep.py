"""Experiment Suite 1 (V4): Statistical Prior Size vs. BPB Pareto Sweep & Exact Step Verification.

Evaluates V4 CompactByteNgramPrior at ~0.5 / 1.4 / 2.2 / 3.8 MB vs. V3 Dense 58 MB prior
on the full 90 MB enwik8 train -> 5 MB Val / 5 MB Test splits.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data import load_enwik8_splits
from src.prior import CompactByteNgramPrior, GPUByteNgramPrior, build_or_load_compact_oof_priors
from src.train import evaluate_prior_only_bpb


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results/v4_prior_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = load_enwik8_splits(Path("data"), train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)

    configs = [
        ("compact_0.5MB", dict(max_k2=4096, max_k3=4096, max_k4=4096, top_k=8)),
        ("compact_1.4MB", dict(max_k2=8192, max_k3=16384, max_k4=16384, top_k=12)),
        ("compact_2.3MB", dict(max_k2=8192, max_k3=24576, max_k4=24576, top_k=16)),
        ("compact_3.8MB", dict(max_k2=16384, max_k3=49152, max_k4=49152, top_k=12)),
    ]

    rows = []
    for name, kw in configs:
        t0 = time.perf_counter()
        if name == "compact_1.4MB":
            # Build and cache full 2-fold OOF priors for the flagship V4 compact config
            _, _, pr = build_or_load_compact_oof_priors(
                splits.train, splits.fold_split_idx, cache_dir=Path("data/prior_cache"), tag="enwik8_90m", **kw
            )
        else:
            pr = CompactByteNgramPrior.fit(splits.train, **kw)
        pr = pr.to(device)

        # Verify probability normalization & O(1) step() equivalence
        test_x = torch.from_numpy(splits.val[:1024].astype(np.int64)).unsqueeze(0).to(device)
        lp_par, ent_par, surp_par = pr(test_x)
        prob_sums = lp_par.exp().sum(dim=-1)
        max_norm_err = float((prob_sums - 1.0).abs().max().item())
        e_par = pr.normalized_entropy_features(ent_par, surp_par)

        st = pr.init_step_state(1, device)
        max_step_lp_err = 0.0
        max_step_ef_err = 0.0
        for t in range(128):
            lp_s, ent_s, surp_s, ef_s = pr.step(test_x[:, t], st)
            max_step_lp_err = max(max_step_lp_err, float((lp_s - lp_par[:, t]).abs().max().item()))
            max_step_ef_err = max(max_step_ef_err, float((ef_s - e_par[:, t]).abs().max().item()))

        # Check OOF-calibrated MoD active rate on val
        val_probe = torch.from_numpy(splits.val[:200_000].astype(np.int64)).unsqueeze(0).to(device)
        _, ent_v, surp_v = pr(val_probe)
        ef_v = pr.normalized_entropy_features(ent_v, surp_v)
        val_active_rate = float(((0.5 * ef_v[..., 0] + 0.5 * ef_v[..., 1]) > 0.0).float().mean().item())

        val_bpb = evaluate_prior_only_bpb(splits.val, pr, batch_size=32, seq_len=512, device=device, max_batches=0)
        test_bpb = evaluate_prior_only_bpb(splits.test, pr, batch_size=32, seq_len=512, device=device, max_batches=0)
        dt = time.perf_counter() - t0
        rec = {
            "name": name,
            "config": kw,
            "rows": pr.num_rows(),
            "deployed_size_mb": round(pr.deployed_size_mb(), 3),
            "val_bpb": round(val_bpb, 4),
            "test_bpb": round(test_bpb, 4),
            "max_prob_sum_err": round(max_norm_err, 6),
            "max_step_lp_err": round(max_step_lp_err, 7),
            "max_step_ef_err": round(max_step_ef_err, 7),
            "val_mod_active_rate": round(val_active_rate, 4),
            "elapsed_s": round(dt, 1),
        }
        rows.append(rec)
        print(
            f"[SWEEP] {name:15s} | size={rec['deployed_size_mb']:5.2f} MB | "
            f"val={rec['val_bpb']:.4f} | test={rec['test_bpb']:.4f} | "
            f"norm_err={rec['max_prob_sum_err']:.4f} | step_err={rec['max_step_lp_err']:.1e} | "
            f"val_act={rec['val_mod_active_rate']*100:.1f}% ({dt:.1f}s)",
            flush=True,
        )
        del pr
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Also measure V3 dense FP16 prior (58 MB) for direct comparison
    t0 = time.perf_counter()
    pr_dense = GPUByteNgramPrior.fit(splits.train, max_k2=16384, max_k3=49152, max_k4=49152).to(device)
    val_bpb = evaluate_prior_only_bpb(splits.val, pr_dense, batch_size=32, seq_len=512, device=device, max_batches=0)
    test_bpb = evaluate_prior_only_bpb(splits.test, pr_dense, batch_size=32, seq_len=512, device=device, max_batches=0)
    val_probe = torch.from_numpy(splits.val[:200_000].astype(np.int64)).unsqueeze(0).to(device)
    _, ent_v, surp_v = pr_dense(val_probe)
    ef_v = pr_dense.normalized_entropy_features(ent_v, surp_v)
    val_active_rate = float(((0.5 * ef_v[..., 0] + 0.5 * ef_v[..., 1]) > 0.0).float().mean().item())
    dt = time.perf_counter() - t0
    rec_dense = {
        "name": "v3_dense_58MB",
        "config": dict(max_k2=16384, max_k3=49152, max_k4=49152, dense_fp16=True),
        "rows": int(pr_dense.all_logp.size(0)),
        "deployed_size_mb": round(pr_dense.deployed_size_mb(), 3),
        "val_bpb": round(val_bpb, 4),
        "test_bpb": round(test_bpb, 4),
        "max_prob_sum_err": 0.0,
        "max_step_lp_err": 0.0,
        "max_step_ef_err": 0.0,
        "val_mod_active_rate": round(val_active_rate, 4),
        "elapsed_s": round(dt, 1),
    }
    rows.append(rec_dense)
    print(
        f"[SWEEP] {'v3_dense_58MB':15s} | size={rec_dense['deployed_size_mb']:5.2f} MB | "
        f"val={rec_dense['val_bpb']:.4f} | test={rec_dense['test_bpb']:.4f} | "
        f"val_act={rec_dense['val_mod_active_rate']*100:.1f}% ({dt:.1f}s)",
        flush=True,
    )

    with open(out_dir / "prior_size_sweep.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved prior sweep to {out_dir / 'prior_size_sweep.json'}")


if __name__ == "__main__":
    main()
