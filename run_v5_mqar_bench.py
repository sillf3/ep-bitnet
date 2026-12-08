"""V5-Hippocampus Phase 1 Verification — Bench 1: Cross-Delimiter Byte-MQAR & Length Extrapolation.

Standard Zoology / Gated-DeltaNet Multi-Query Associative Recall (MQAR) adapted cleanly
to the 256-byte vocabulary with a strict cross-delimiter anti-copying test:
  - Write format :  <key_byte>=<val_byte>   (K=24 unique pairs interleaved with low-entropy filler)
  - Query format :  <key_byte>:<val_byte>   (cross-delimiter ':' != '=' -> literal N-gram copy FAILS!)
  - Also probes  :  Verbatim <key_byte>=<val_byte> (1-shot episodic copy) & Key-Overwrite (State Update!)

Trained strictly at L_train=256 (K=24 pairs, 24 queries/seq, 600 steps), then evaluated ZERO-SHOT on:
  - In-length L=256 (K=24)
  - 2x Extrapolation L=512  (K=24, 2x distractor span)
  - 4x Extrapolation L=1024 (K=24, 4x distractor span)
  - Dynamic Overwrite Test (L=256: write k=v1, later overwrite k=v2, query k:? -> must output v2, NOT v1!)

Compares 5 matched ~2M-param byte models:
  1. V4_B0_Transformer            (RoPE Attention, O(N) KV-cache)
  2. V4_B1_LinearSSM              (V4 Additive GLA, O(1) state)
  3. V5_DeltaSSM_Pure             (Gated Delta Rule, O(1) state, no surprise gating)
  4. V5_Hippocampus_BF16          (Surprise-Gated Delta + Online Episodic Surprise, O(1) state)
  5. V5_Hippocampus_BitNet        (1.58-bit Slow Cortex + Surprise-Gated Delta + Episodic, O(1) state)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.bitlinear import model_size_report
from src.model import EPBitNetModel, ModelConfig
from src.train import cosine_lr, make_amp_ctx, resolve_amp, set_seed

# 64 distinct key bytes (128..191) and 64 distinct value bytes (192..255) — disjoint from ASCII filler & delimiters!
KEY_VOCAB = np.arange(128, 192, dtype=np.uint8)
VAL_VOCAB = np.arange(192, 256, dtype=np.uint8)
EQ_BYTE = ord("=")
COL_BYTE = ord(":")
SEP_BYTE = ord(" ")

FILLER_TEXT = (
    b" the routine telemetry channel reports nominal status across all local nodes."
    b" background housekeeping process checked standard system buffers without error."
    b" periodic synchronization heartbeat confirmed steady clock alignment on bus."
)
FILLER_ARR = np.frombuffer(FILLER_TEXT * 16, dtype=np.uint8)


def generate_mqar_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    rng: np.random.Generator,
    device: torch.device,
    verbatim: bool = False,
    overwrite_frac: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of cross-delimiter (or overwrite / verbatim) Byte-MQAR sequences.

    Each write is 4 bytes:  ' ' <k> '=' <v>
    Each query is 4 bytes:  ' ' <k> ':' <v>   (or '=' if verbatim=True)
    Target value byte <v> is predicted directly at the ':' (or '=') position.
    """
    n_overwrites = int(round(n_pairs * overwrite_frac))
    n_writes_total = n_pairs + n_overwrites
    query_zone_len = n_pairs * 4 + 4
    write_zone_len = seq_len - query_zone_len - 1
    assert write_zone_len >= n_writes_total * 4, f"seq_len={seq_len} too short"

    seq_x = np.empty((batch_size, seq_len), dtype=np.uint8)
    seq_y = np.empty((batch_size, seq_len), dtype=np.uint8)
    val_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    q_delim = EQ_BYTE if verbatim else COL_BYTE

    for b in range(batch_size):
        # Sample n_pairs unique keys and initial values
        keys = rng.choice(KEY_VOCAB, size=n_pairs, replace=False)
        vals = rng.choice(VAL_VOCAB, size=n_pairs, replace=True)

        # Build sequence of write events (k, v) and track latest ground-truth value per key
        write_events = [(int(keys[i]), int(vals[i])) for i in range(n_pairs)]
        latest_val = {int(keys[i]): int(vals[i]) for i in range(n_pairs)}

        if n_overwrites > 0:
            ov_indices = rng.choice(n_pairs, size=n_overwrites, replace=False)
            for idx in ov_indices:
                k_ov = int(keys[idx])
                old_v = latest_val[k_ov]
                # Ensure strictly DIFFERENT new value!
                new_v = int(rng.choice(VAL_VOCAB))
                while new_v == old_v:
                    new_v = int(rng.choice(VAL_VOCAB))
                write_events.append((k_ov, new_v))
                latest_val[k_ov] = new_v

        # Fill entire sequence with repetitive low-entropy boilerplate first
        f_off = int(rng.integers(0, len(FILLER_TEXT)))
        full = FILLER_ARR[f_off : f_off + seq_len + 1].copy()

        # Place write events cleanly across [0, write_zone_len) with variable low-entropy gaps
        total_gap = write_zone_len - n_writes_total * 4
        raw_w = rng.uniform(0.4, 1.6, size=n_writes_total + 1)
        gaps = np.floor(raw_w / raw_w.sum() * total_gap).astype(np.int64)
        gaps[-1] += total_gap - int(gaps.sum())

        pos = 0
        for wi, (k_b, v_b) in enumerate(write_events):
            pos += int(gaps[wi])
            full[pos] = SEP_BYTE
            full[pos + 1] = k_b
            full[pos + 2] = EQ_BYTE
            full[pos + 3] = v_b
            pos += 4

        # Place shuffled queries in the tail [write_zone_len, seq_len)
        q_pos = write_zone_len
        q_order = rng.permutation(n_pairs)
        for idx in q_order:
            k_b = int(keys[idx])
            v_true = latest_val[k_b]
            full[q_pos] = SEP_BYTE
            full[q_pos + 1] = k_b
            full[q_pos + 2] = q_delim
            full[q_pos + 3] = v_true
            # Input at q_pos + 2 is q_delim (':' or '='); target y[q_pos + 2] is full[q_pos + 3] == v_true!
            val_mask[b, q_pos + 2] = True
            q_pos += 4

        seq_x[b] = full[:-1]
        seq_y[b] = full[1:]

    return (
        torch.from_numpy(seq_x.astype(np.int64)).to(device),
        torch.from_numpy(seq_y.astype(np.int64)).to(device),
        torch.from_numpy(val_mask).to(device),
    )


def build_mqar_configs() -> Dict[str, ModelConfig]:
    dm, nl, nh = 192, 4, 4
    return {
        "V4_B0_Transformer": ModelConfig(
            name="V4_B0_Transformer",
            backbone_type="transformer",
            use_bitlinear=False,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=2.84,
            max_seq_len=256,
        ),
        "V4_B1_LinearSSM": ModelConfig(
            name="V4_B1_LinearSSM",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V5_DeltaSSM_Pure": ModelConfig(
            name="V5_DeltaSSM_Pure",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V5_Hippocampus_BF16": ModelConfig(
            name="V5_Hippocampus_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            aux_neural_loss_weight=0.3,
            use_entropy_film=True,
            use_episodic_prior=True,
            episodic_window=2048,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V5_Hippocampus_BitNet": ModelConfig(
            name="V5_Hippocampus_BitNet",
            backbone_type="delta_ssm",
            use_bitlinear=True,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            aux_neural_loss_weight=0.3,
            use_entropy_film=True,
            use_episodic_prior=True,
            episodic_window=2048,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
    }


@torch.no_grad()
def evaluate_mqar(
    model: EPBitNetModel,
    seq_len: int,
    n_pairs: int,
    n_batches: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    seed: int = 999,
    verbatim: bool = False,
    overwrite_frac: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    amp_ctx = make_amp_ctx(device, amp_dtype)

    correct = 0
    total = 0
    total_nll = 0.0

    for _ in range(n_batches):
        x, y, val_mask = generate_mqar_batch(
            batch_size, seq_len, n_pairs, rng, device, verbatim=verbatim, overwrite_frac=overwrite_frac
        )
        with amp_ctx:
            logits, _ = model(x, prior=None)
        preds = logits.argmax(dim=-1)
        correct += int((preds[val_mask] == y[val_mask]).sum().item())
        total += int(val_mask.sum().item())
        nll = F.cross_entropy(logits[val_mask].float(), y[val_mask], reduction="sum")
        total_nll += float(nll.item())

    return {
        "acc": round(100.0 * correct / max(total, 1), 2),
        "val_bpb": round((total_nll / max(total, 1)) / math.log(2.0), 4),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = resolve_amp(device, "auto")
    out_dir = Path("results/v5_phase1_mqar")
    out_dir.mkdir(parents=True, exist_ok=True)

    steps = 800
    batch_size = 64
    seq_len = 256
    n_pairs = 24
    base_lr = 2.5e-3

    cfgs = build_mqar_configs()
    all_results: Dict[str, dict] = {}

    print(
        f"=== V5-Hippocampus Bench 1: Cross-Delimiter Byte-MQAR + Overwrite + Length Extrapolation ===\n"
        f"Device={device} | steps={steps} | bs={batch_size} | L_train={seq_len} | K={n_pairs} pairs\n",
        flush=True,
    )

    for name, cfg in cfgs.items():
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
            lr_now = cosine_lr(step - 1, steps, lr_use, lr_use * 0.05, warmup=60)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # Train with 25% dynamic key overwrites so models must support state update, not just static append!
            x, y, val_mask = generate_mqar_batch(
                batch_size, seq_len, n_pairs, rng, device, verbatim=False, overwrite_frac=0.25
            )
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, _ = model(x, prior=None)
                # Standard MQAR query-value CE + tiny 0.05 auxiliary LM loss on background stream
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

            if step in (200, 400, 600, steps):
                ev = evaluate_mqar(model, 256, n_pairs, n_batches=8, batch_size=32, device=device, amp_dtype=amp_dtype, seed=777)
                print(
                    f"  [{name:22s}] step {step:4d}/{steps} | L=256 acc={ev['acc']:6.2f}% | val_bpb={ev['val_bpb']:.3f}",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        res_256 = evaluate_mqar(model, 256, n_pairs, n_batches=16, batch_size=32, device=device, amp_dtype=amp_dtype, seed=1001)
        res_256_ov = evaluate_mqar(model, 256, n_pairs, n_batches=16, batch_size=32, device=device, amp_dtype=amp_dtype, seed=1005, overwrite_frac=0.50)
        res_512 = evaluate_mqar(model, 512, n_pairs, n_batches=12, batch_size=16, device=device, amp_dtype=amp_dtype, seed=1002)
        res_1024 = evaluate_mqar(model, 1024, n_pairs, n_batches=8, batch_size=8, device=device, amp_dtype=amp_dtype, seed=1003)
        res_verb = evaluate_mqar(model, 512, n_pairs, n_batches=12, batch_size=16, device=device, amp_dtype=amp_dtype, seed=1004, verbatim=True)

        all_results[name] = {
            "params_m": sz["total_params_m"],
            "packed_mb": sz["packed_size_mb"],
            "train_s": round(elapsed, 1),
            "L256_cross": res_256,
            "L256_overwrite50": res_256_ov,
            "L512_cross_2x": res_512,
            "L1024_cross_4x": res_1024,
            "L512_verbatim": res_verb,
        }
        print(
            f"==> DONE {name:22s} ({elapsed:4.1f}s, {sz['packed_size_mb']:.2f} MB) | "
            f"L=256={res_256['acc']:5.1f}% | Overwrite50%={res_256_ov['acc']:5.1f}% | "
            f"2x(L=512)={res_512['acc']:5.1f}% | 4x(L=1024)={res_1024['acc']:5.1f}% | Verbatim@512={res_verb['acc']:5.1f}%\n",
            flush=True,
        )

    with open(out_dir / "mqar_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    lines = [
        "# V5-Hippocampus Bench 1: Cross-Delimiter Byte-MQAR, State Overwrite & 4x Length Extrapolation",
        "",
        "Trained strictly at `L=256` (`K=24` pairs, `<k>=<v>` -> `<k>:<v>` cross-delimiter, 25% key overwrite), zero fine-tuning at `L=512 / 1024`.",
        "",
        "| Model | Packed Size | Train Time | In-Len `L=256` | Overwrite `50%` | 2x Extrap `L=512` | 4x Extrap `L=1024` | Verbatim `L=512` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in all_results.items():
        lines.append(
            f"| `{name}` | {r['packed_mb']:.2f} MB | {r['train_s']:.1f}s | "
            f"**{r['L256_cross']['acc']:.1f}%** | **{r['L256_overwrite50']['acc']:.1f}%** | "
            f"**{r['L512_cross_2x']['acc']:.1f}%** | **{r['L1024_cross_4x']['acc']:.1f}%** | "
            f"{r['L512_verbatim']['acc']:.1f}% |"
        )
    (out_dir / "mqar_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
