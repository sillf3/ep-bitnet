"""Training, BPB evaluation, auto FP16/BF16 AMP, exact RNG resume, and O(1) sample generation (V4)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .bitlinear import model_size_report
from .data import ByteSplits, iter_eval_batches, sample_train_batch
from .model import EPBitNetModel, ModelConfig

LN2 = math.log(2.0)


@dataclass
class TrainConfig:
    steps: int = 1200
    batch_size: int = 24
    grad_accum: int = 2
    seq_len: int = 512
    lr: float = 1.5e-3
    bitlinear_lr_mult: float = 1.25  # Explicitly disclosed & configurable LR multiplier for 1.58-bit STE
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 40      # 0 => evaluate entire val/test split (standard 5MB enwik8)
    mid_eval_batches: int = 48  # Consistent fixed val subset used for mid-training curves when eval_batches == 0
    save_every: int = 500
    resume: bool = False
    save_best: bool = True
    seed: int = 42
    amp_mode: str = "auto"      # "auto", "bf16", "fp16", "fp32"
    use_compile: bool = False
    use_triton: bool = False    # V5 GPU Triton G2 (SRAM Delta + fused STE BitLinear + TritonRMSNorm)


def resolve_amp(device: torch.device, amp_mode: str) -> Tuple[Optional[torch.dtype], bool]:
    if device.type != "cuda" or amp_mode == "fp32":
        return None, False
    if amp_mode == "bf16":
        return torch.bfloat16, False
    if amp_mode == "fp16":
        return torch.float16, True
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def make_amp_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is not None and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
    return torch.amp.autocast(device_type="cpu", enabled=False)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * float(step + 1) / float(max(warmup, 1))
    progress = float(step - warmup) / float(max(total_steps - warmup, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_bpb(
    model: EPBitNetModel,
    data: np.ndarray,
    prior,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    max_batches: Optional[int] = None,
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    num_loops: Optional[int] = None,
    early_exit_thr: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate Bits Per Byte (BPB) and inference throughput deterministically."""
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    patch_lens = []
    gate_means = []
    epi_gate_means = []
    ood_tau_means = []
    active_ratios = []
    padded_ratios = []
    early_exit_rates = []

    amp_ctx = make_amp_ctx(device, amp_dtype)
    batch_cap = None if (max_batches is None or max_batches <= 0) else max_batches

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y in iter_eval_batches(data, batch_size, seq_len, device, max_batches=batch_cap):
        with amp_ctx:
            if num_loops is not None or early_exit_thr is not None:
                logits, stats = model(x, prior=prior, num_loops=num_loops, early_exit_thr=early_exit_thr)
            else:
                logits, stats = model(x, prior=prior)
            loss = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_bytes += int(y.numel())
        patch_lens.append(stats["avg_patch_len"])
        gate_means.append(stats["prior_gate_mean"])
        epi_gate_means.append(stats.get("episodic_gate_mean", 0.0))
        ood_tau_means.append(stats.get("ood_tau_mean", 0.0))
        active_ratios.append(stats.get("active_compute_ratio", 1.0))
        padded_ratios.append(stats.get("padded_compute_ratio", stats.get("active_compute_ratio", 1.0)))
        early_exit_rates.append(stats.get("early_exit_rate", 0.0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-6)

    bpb = (total_nll / max(total_bytes, 1)) / LN2
    return {
        "bpb": bpb,
        "eval_bytes": total_bytes,
        "eval_bytes_per_sec": total_bytes / dt,
        "avg_patch_len": float(np.mean(patch_lens)) if patch_lens else 1.0,
        "prior_gate_mean": float(np.mean(gate_means)) if gate_means else 0.0,
        "episodic_gate_mean": float(np.mean(epi_gate_means)) if epi_gate_means else 0.0,
        "ood_tau_mean": float(np.mean(ood_tau_means)) if ood_tau_means else 0.0,
        "active_compute_ratio": float(np.mean(active_ratios)) if active_ratios else 1.0,
        "padded_compute_ratio": float(np.mean(padded_ratios)) if padded_ratios else 1.0,
        "early_exit_rate": float(np.mean(early_exit_rates)) if early_exit_rates else 0.0,
    }


@torch.no_grad()
def evaluate_prior_only_bpb(
    data: np.ndarray,
    prior,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    max_batches: Optional[int] = 40,
) -> float:
    """Measure standalone statistical prior BPB (zero neural parameters)."""
    total_nll = 0.0
    total_bytes = 0
    batch_cap = None if (max_batches is None or max_batches <= 0) else max_batches
    for x, y in iter_eval_batches(data, batch_size, seq_len, device, max_batches=batch_cap):
        log_p, _, _ = prior(x)
        nll = F.nll_loss(log_p.reshape(-1, 256), y.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_bytes += int(y.numel())
    return (total_nll / max(total_bytes, 1)) / LN2


@torch.no_grad()
def sample_bytes(
    model: EPBitNetModel,
    prior,
    prompt_text: str,
    max_new_bytes: int,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int = 32,
) -> str:
    """Autoregressive byte generation (uses true O(1) forward_step for flat/MoD models)."""
    model.eval()
    raw = list(prompt_text.encode("utf-8"))
    if not model.is_hierarchical and (not model.needs_prior() or hasattr(prior, "step")):
        dtype = next(model.parameters()).dtype
        state = model.init_inference_state(1, device, dtype, prior=prior)
        logits = None
        for b in raw:
            logits, state = model.forward_step(torch.tensor([b], dtype=torch.long, device=device), state, prior=prior)
        out_bytes = list(raw)
        for _ in range(max_new_bytes):
            next_logits = logits[0].float() / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[-1]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_b = int(torch.multinomial(probs, num_samples=1).item())
            out_bytes.append(next_b)
            logits, state = model.forward_step(torch.tensor([next_b], dtype=torch.long, device=device), state, prior=prior)
        return bytes(out_bytes).decode("utf-8", errors="replace")

    x = torch.tensor([raw], dtype=torch.long, device=device)
    max_ctx = model.cfg.max_seq_len
    for _ in range(max_new_bytes):
        x_cond = x[:, -max_ctx:]
        logits, _ = model(x_cond, prior=prior)
        next_logits = logits[:, -1, :].float() / max(temperature, 1e-4)
        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(next_logits, dim=-1)
        next_b = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_b], dim=1)
    return bytes(x[0].tolist()).decode("utf-8", errors="replace")


def train_and_evaluate(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    splits: ByteSplits,
    prior_for_a,
    prior_for_b,
    prior_full,
    device: torch.device,
    out_dir: Path,
    run_id: Optional[str] = None,
) -> Dict:
    """Train one model configuration with strict 2-fold OOF prior, consistent val selection, and exact resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    file_stem = run_id if run_id is not None else model_cfg.name
    json_path = out_dir / f"{file_stem}.json"
    ckpt_path = out_dir / f"{file_stem}_ckpt.pt"
    best_path = out_dir / f"{file_stem}_best.pt"

    if train_cfg.resume and json_path.exists():
        print(f"[RESUME] Skipping already-completed run: {file_stem} ({json_path})", flush=True)
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    set_seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)

    raw_model = EPBitNetModel(model_cfg).to(device)
    size_info = model_size_report(raw_model)
    prior_mb = float(prior_full.deployed_size_mb()) if (raw_model.needs_prior() and prior_full is not None and hasattr(prior_full, "deployed_size_mb")) else 0.0
    mtp_mb = (
        sum(p.numel() * 2 for p in raw_model.mtp.parameters()) / (1024.0 * 1024.0)
        if getattr(raw_model, "mtp", None) is not None
        else 0.0
    )
    size_info["prior_deployed_mb"] = round(prior_mb, 3)
    size_info["mtp_heads_mb"] = round(mtp_mb, 3)
    size_info["total_deployed_mb"] = round(size_info["packed_size_mb"] + prior_mb, 3)
    size_info["compression_deployed_mb"] = round(size_info["packed_size_mb"] - mtp_mb + prior_mb, 3)

    if train_cfg.use_triton and device.type == "cuda":
        try:
            from gpu_triton import accelerate_v5_model

            t_stats = accelerate_v5_model(raw_model, mode="train", dot_precision="tf32")
            print(
                f"[triton-g2] Activated GPU Triton training kernels "
                f"(delta={t_stats['n_delta_mixers']}, bitlin={t_stats['n_bitlinears']}, rmsnorm={t_stats['n_rmsnorms']})",
                flush=True,
            )
        except Exception as exc:
            print(f"[triton-g2] Fallback to standard PyTorch kernels: {exc}", flush=True)

    amp_dtype, use_scaler = resolve_amp(device, train_cfg.amp_mode)
    amp_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    decay_params = []
    nodecay_params = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    lr_mult = train_cfg.bitlinear_lr_mult if model_cfg.use_bitlinear else 1.0
    base_lr = train_cfg.lr * lr_mult
    min_lr = base_lr * train_cfg.min_lr_ratio

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=base_lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    start_step = 0
    history = []
    best_mid_val_bpb = float("inf")
    best_step = 0
    total_train_bytes = 0
    prev_elapsed = 0.0

    if train_cfg.resume and ckpt_path.exists():
        print(f"[RESUME] Loading checkpoint {ckpt_path} ...", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt["step"])
        best_mid_val_bpb = float(ckpt["best_mid_val_bpb"])
        best_step = int(ckpt["best_step"])
        history = list(ckpt["history"])
        total_train_bytes = int(ckpt["total_train_bytes"])
        prev_elapsed = float(ckpt["elapsed_s"])
        if "rng_state" in ckpt:
            rng.bit_generator.state = ckpt["rng_state"]
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), device)
        print(f"[RESUME] Resuming {file_stem} from step {start_step}/{train_cfg.steps} (best_mid_val={best_mid_val_bpb:.4f})", flush=True)

    model: torch.nn.Module = raw_model
    if train_cfg.use_compile and device.type == "cuda":
        try:
            model = torch.compile(raw_model)
        except Exception as exc:
            print(f"[compile] Fallback to eager mode: {exc}", flush=True)
            model = raw_model

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    amp_ctx = make_amp_ctx(device, amp_dtype)
    mid_eval_cap = train_cfg.eval_batches if train_cfg.eval_batches > 0 else train_cfg.mid_eval_batches

    print(
        f"\n{'='*80}\n"
        f"[RUN] {file_stem} | Params={size_info['total_params_m']:.2f}M "
        f"(Neural={size_info['packed_size_mb']:.2f} MB + Prior={prior_mb:.2f} MB = Total={size_info['total_deployed_mb']:.2f} MB) | "
        f"lr={base_lr:.2e} | amp={amp_label} | bit1.58={model_cfg.use_bitlinear}(sn={model_cfg.single_norm}) | "
        f"mod={model_cfg.use_entropy_mod}({model_cfg.mod_routing_mode},dt={model_cfg.use_mod_delta_t}) | "
        f"prior={model_cfg.use_prior_residual}(drop={model_cfg.prior_dropout},aux={model_cfg.aux_neural_loss_weight},b0={model_cfg.prior_gate_init_bias})\n"
        f"{'='*80}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train_start = time.perf_counter()
    running_nll = 0.0
    running_cnt = 0

    for step in range(start_step + 1, train_cfg.steps + 1):
        model.train()
        lr_now = cosine_lr(step - 1, train_cfg.steps, base_lr, min_lr, train_cfg.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_nll = 0.0
        for acc in range(train_cfg.grad_accum):
            use_fold_a = ((step + acc) % 2) == 0
            if use_fold_a:
                x, y = sample_train_batch(
                    splits.train,
                    train_cfg.batch_size,
                    train_cfg.seq_len,
                    rng,
                    device,
                    start_offset=0,
                    end_offset=splits.fold_split_idx,
                )
                step_prior = prior_for_a
            else:
                x, y = sample_train_batch(
                    splits.train,
                    train_cfg.batch_size,
                    train_cfg.seq_len,
                    rng,
                    device,
                    start_offset=splits.fold_split_idx,
                    end_offset=len(splits.train),
                )
                step_prior = prior_for_b

            with amp_ctx:
                if getattr(raw_model, "mtp", None) is not None:
                    logits, _ = model(x, prior=step_prior if raw_model.needs_prior() else None, targets=y)
                else:
                    logits, _ = model(x, prior=step_prior if raw_model.needs_prior() else None)
                loss = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1))
                total_loss = loss
                if (
                    model_cfg.aux_neural_loss_weight > 0.0
                    and getattr(raw_model, "_last_neural_logits", None) is not None
                ):
                    aux_loss = F.cross_entropy(
                        raw_model._last_neural_logits.reshape(-1, 256).float(), y.reshape(-1)
                    )
                    total_loss = total_loss + model_cfg.aux_neural_loss_weight * aux_loss
                    raw_model._last_neural_logits = None
                # V6 Module B: Deep supervision on intermediate reasoning loops (r < R-1)
                loop_lgs = getattr(raw_model, "_last_loop_logits", None)
                if model_cfg.loop_aux_loss_weight > 0.0 and loop_lgs:
                    loop_loss = sum(
                        F.cross_entropy(lg.reshape(-1, 256).float(), y.reshape(-1))
                        for lg in loop_lgs
                    ) / float(len(loop_lgs))
                    total_loss = total_loss + model_cfg.loop_aux_loss_weight * loop_loss
                    raw_model._last_loop_logits = []
                # V6 Module C: Strictly-causal Sequential Byte-MTP auxiliary loss
                mtp_lgs = getattr(raw_model, "_last_mtp_logits", None)
                if model_cfg.mtp_loss_weight > 0.0 and mtp_lgs:
                    mtp_loss = sum(
                        F.cross_entropy(lg.reshape(-1, 256).float(), y[:, k + 1 :].reshape(-1))
                        for k, lg in enumerate(mtp_lgs)
                    ) / float(len(mtp_lgs))
                    total_loss = total_loss + model_cfg.mtp_loss_weight * mtp_loss
                    raw_model._last_mtp_logits = []
                scaled_loss = total_loss / train_cfg.grad_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_nll += float(loss.item()) / train_cfg.grad_accum
            total_train_bytes += int(y.numel())

        if use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip)
            optimizer.step()

        running_nll += step_nll
        running_cnt += 1

        if step == 1 or step % train_cfg.eval_every == 0 or step == train_cfg.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = prev_elapsed + (time.perf_counter() - t_train_start)
            train_bpb = (running_nll / max(running_cnt, 1)) / LN2
            running_nll = 0.0
            running_cnt = 0

            # Always evaluate on the exact same val subset mid-training for apples-to-apples curves & best selection
            val_metrics = evaluate_bpb(
                raw_model,
                splits.val,
                prior=prior_full if raw_model.needs_prior() else None,
                batch_size=train_cfg.batch_size,
                seq_len=train_cfg.seq_len,
                device=device,
                max_batches=mid_eval_cap,
                amp_dtype=amp_dtype,
            )
            if val_metrics["bpb"] < best_mid_val_bpb:
                best_mid_val_bpb = val_metrics["bpb"]
                best_step = step
                if train_cfg.save_best:
                    torch.save(
                        {
                            "model_cfg": model_cfg.to_dict(),
                            "model_state_dict": raw_model.state_dict(),
                            "step": step,
                            "mid_val_bpb": best_mid_val_bpb,
                        },
                        best_path,
                    )

            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "train_bpb": round(train_bpb, 4),
                "val_bpb": round(val_metrics["bpb"], 4),
                "val_eval_bytes": int(val_metrics["eval_bytes"]),
                "avg_patch_len": round(val_metrics["avg_patch_len"], 2),
                "active_compute_ratio": round(val_metrics["active_compute_ratio"], 3),
                "padded_compute_ratio": round(val_metrics["padded_compute_ratio"], 3),
                "prior_gate_mean": round(val_metrics["prior_gate_mean"], 3),
                "eval_bytes_per_sec": round(val_metrics["eval_bytes_per_sec"], 1),
            }
            history.append(rec)
            print(
                f"  step {step:5d}/{train_cfg.steps} | "
                f"train_bpb={train_bpb:.4f} | val_bpb={val_metrics['bpb']:.4f} | "
                f"act={val_metrics['active_compute_ratio']*100:.1f}%(pad={val_metrics['padded_compute_ratio']*100:.1f}%) | "
                f"gate={val_metrics['prior_gate_mean']:.3f} | "
                f"eval_kB/s={val_metrics['eval_bytes_per_sec']/1000:.1f} | "
                f"t={elapsed:.1f}s",
                flush=True,
            )

        if train_cfg.save_every > 0 and (step % train_cfg.save_every == 0) and step < train_cfg.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = prev_elapsed + (time.perf_counter() - t_train_start)
            torch.save(
                {
                    "step": step,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "best_mid_val_bpb": best_mid_val_bpb,
                    "best_step": best_step,
                    "history": history,
                    "total_train_bytes": total_train_bytes,
                    "elapsed_s": elapsed,
                    "rng_state": rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                },
                ckpt_path,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time = max(prev_elapsed + (time.perf_counter() - t_train_start), 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    # Consistent full-split validation selection (fixes P1-3 mid-val vs full-val mismatch)
    if train_cfg.save_best and best_path.exists() and best_step != train_cfg.steps:
        final_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        full_val_final = evaluate_bpb(
            raw_model, splits.val, prior=prior_full if raw_model.needs_prior() else None,
            batch_size=train_cfg.batch_size, seq_len=train_cfg.seq_len, device=device,
            max_batches=train_cfg.eval_batches, amp_dtype=amp_dtype,
        )
        best_sd = torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"]
        raw_model.load_state_dict(best_sd)
        full_val_best = evaluate_bpb(
            raw_model, splits.val, prior=prior_full if raw_model.needs_prior() else None,
            batch_size=train_cfg.batch_size, seq_len=train_cfg.seq_len, device=device,
            max_batches=train_cfg.eval_batches, amp_dtype=amp_dtype,
        )
        if full_val_final["bpb"] <= full_val_best["bpb"]:
            raw_model.load_state_dict(final_sd)
            full_val_metrics = full_val_final
            best_step = train_cfg.steps
            torch.save(
                {"model_cfg": model_cfg.to_dict(), "model_state_dict": raw_model.state_dict(),
                 "step": best_step, "val_bpb": full_val_metrics["bpb"]},
                best_path,
            )
        else:
            full_val_metrics = full_val_best
    else:
        full_val_metrics = evaluate_bpb(
            raw_model, splits.val, prior=prior_full if raw_model.needs_prior() else None,
            batch_size=train_cfg.batch_size, seq_len=train_cfg.seq_len, device=device,
            max_batches=train_cfg.eval_batches, amp_dtype=amp_dtype,
        )

    test_metrics = evaluate_bpb(
        raw_model,
        splits.test,
        prior=prior_full if raw_model.needs_prior() else None,
        batch_size=train_cfg.batch_size,
        seq_len=train_cfg.seq_len,
        device=device,
        max_batches=train_cfg.eval_batches,
        amp_dtype=amp_dtype,
    )

    sample_out = sample_bytes(
        raw_model,
        prior=prior_full if raw_model.needs_prior() else None,
        prompt_text="<title>Artificial intelligence</title>\n<text>In computer science, ",
        max_new_bytes=160,
        device=device,
    )

    result = {
        "name": model_cfg.name,
        "run_id": file_stem,
        "seed": train_cfg.seed,
        "amp_mode": amp_label,
        "effective_base_lr": base_lr,
        "model_cfg": model_cfg.to_dict(),
        "train_cfg": asdict(train_cfg),
        "size": size_info,
        "best_val_bpb": round(full_val_metrics["bpb"], 4),
        "val_eval_bytes": int(full_val_metrics["eval_bytes"]),
        "best_step": best_step,
        "final_val_bpb": round(full_val_metrics["bpb"], 4),
        "test_bpb": round(test_metrics["bpb"], 4),
        "test_eval_bytes": int(test_metrics["eval_bytes"]),
        "avg_patch_len": round(test_metrics["avg_patch_len"], 2),
        "active_compute_ratio": round(test_metrics["active_compute_ratio"], 3),
        "padded_compute_ratio": round(test_metrics["padded_compute_ratio"], 3),
        "prior_gate_mean": round(test_metrics["prior_gate_mean"], 3),
        "episodic_gate_mean": round(test_metrics.get("episodic_gate_mean", 0.0), 3),
        "train_bytes_per_sec": round(total_train_bytes / total_train_time, 1),
        "eval_bytes_per_sec": round(test_metrics["eval_bytes_per_sec"], 1),
        "total_train_time_s": round(total_train_time, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "sample_text": sample_out,
        "history": history,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if ckpt_path.exists():
        ckpt_path.unlink()

    print(
        f"[DONE] {file_stem} | Full Val BPB={result['best_val_bpb']:.4f} | "
        f"Full Test BPB={result['test_bpb']:.4f} | "
        f"Total Size={size_info['total_deployed_mb']:.2f} MB | VRAM={peak_vram_mb:.0f} MB",
        flush=True,
    )

    del model, raw_model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result
