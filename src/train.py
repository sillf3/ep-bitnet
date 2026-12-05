"""Training, BPB evaluation, auto FP16/BF16 AMP, checkpoint/resume, and sample generation."""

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
from .prior import GPUByteNgramPrior

LN2 = math.log(2.0)


@dataclass
class TrainConfig:
    steps: int = 1200
    batch_size: int = 24
    grad_accum: int = 2         # effective batch = batch_size * grad_accum * seq_len bytes/step
    seq_len: int = 512
    lr: float = 1.5e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 40      # 0 => evaluate entire val/test split (standard 5MB enwik8)
    save_every: int = 500       # checkpoint interval for Colab disconnect protection (0 = off)
    resume: bool = False        # resume from existing checkpoint / skip finished runs
    save_best: bool = True      # save best_model weights for lossless compression & analysis
    seed: int = 42
    amp_mode: str = "auto"      # "auto", "bf16", "fp16", "fp32"
    use_compile: bool = False   # torch.compile (great on Linux/Colab L4/A100)


def resolve_amp(device: torch.device, amp_mode: str) -> Tuple[Optional[torch.dtype], bool]:
    """Return (autocast_dtype_or_None, use_grad_scaler).

    - On L4 / A100 / RTX 50xx: auto -> bfloat16 (no scaler needed)
    - On Colab Free T4 (sm_75): auto -> float16 + GradScaler
    - On CPU: no autocast
    """
    if device.type != "cuda" or amp_mode == "fp32":
        return None, False
    if amp_mode == "bf16":
        return torch.bfloat16, False
    if amp_mode == "fp16":
        return torch.float16, True
    # auto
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
    prior: Optional[GPUByteNgramPrior],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    max_batches: Optional[int] = None,
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> Dict[str, float]:
    """Evaluate Bits Per Byte (BPB) and inference throughput deterministically."""
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    patch_lens = []
    gate_means = []
    active_ratios = []

    amp_ctx = make_amp_ctx(device, amp_dtype)
    batch_cap = None if (max_batches is None or max_batches <= 0) else max_batches

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y in iter_eval_batches(data, batch_size, seq_len, device, max_batches=batch_cap):
        with amp_ctx:
            logits, stats = model(x, prior=prior)
            loss = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_bytes += int(y.numel())
        patch_lens.append(stats["avg_patch_len"])
        gate_means.append(stats["prior_gate_mean"])
        active_ratios.append(stats.get("active_compute_ratio", 1.0))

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
        "active_compute_ratio": float(np.mean(active_ratios)) if active_ratios else 1.0,
    }


@torch.no_grad()
def evaluate_prior_only_bpb(
    data: np.ndarray,
    prior: GPUByteNgramPrior,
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
    prior: Optional[GPUByteNgramPrior],
    prompt_text: str,
    max_new_bytes: int,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int = 32,
) -> str:
    """Autoregressive byte generation sanity check."""
    model.eval()
    raw = list(prompt_text.encode("utf-8"))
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


def _unwrap_model(model: torch.nn.Module) -> EPBitNetModel:
    return getattr(model, "_orig_mod", model)


def train_and_evaluate(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    splits: ByteSplits,
    prior_for_a: Optional[GPUByteNgramPrior],
    prior_for_b: Optional[GPUByteNgramPrior],
    prior_full: Optional[GPUByteNgramPrior],
    device: torch.device,
    out_dir: Path,
    run_id: Optional[str] = None,
) -> Dict:
    """Train one model configuration with strict 2-fold OOF prior, auto AMP, and Colab resume."""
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

    base_lr = train_cfg.lr * (1.25 if model_cfg.use_bitlinear else 1.0)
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
    best_val_bpb = float("inf")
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
        best_val_bpb = float(ckpt["best_val_bpb"])
        best_step = int(ckpt["best_step"])
        history = list(ckpt["history"])
        total_train_bytes = int(ckpt["total_train_bytes"])
        prev_elapsed = float(ckpt["elapsed_s"])
        if "rng_state" in ckpt:
            rng.bit_generator.state = ckpt["rng_state"]
        print(f"[RESUME] Resuming {file_stem} from step {start_step}/{train_cfg.steps} (best_val_bpb={best_val_bpb:.4f})", flush=True)

    model: torch.nn.Module = raw_model
    if train_cfg.use_compile and device.type == "cuda":
        try:
            model = torch.compile(raw_model)
            print(f"[compile] Enabled torch.compile for {file_stem}", flush=True)
        except Exception as exc:  # pragma: no cover
            print(f"[compile] Fallback to eager mode: {exc}", flush=True)
            model = raw_model

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    amp_ctx = make_amp_ctx(device, amp_dtype)

    print(
        f"\n{'='*76}\n"
        f"[RUN] {file_stem} | Params={size_info['total_params_m']:.2f}M "
        f"(Packed={size_info['packed_size_mb']:.2f} MB vs BF16={size_info['bf16_size_mb']:.2f} MB) | "
        f"amp={amp_label} | chunk={model_cfg.chunk_mode} | mod={model_cfg.use_entropy_mod} | "
        f"bit1.58={model_cfg.use_bitlinear} | "
        f"prior={model_cfg.use_prior_residual}(drop={model_cfg.prior_dropout},aux={model_cfg.aux_neural_loss_weight}) | "
        f"film={model_cfg.use_entropy_film}\n"
        f"{'='*76}",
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
                    total_loss = loss + model_cfg.aux_neural_loss_weight * aux_loss
                    raw_model._last_neural_logits = None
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

            # Quick mid-training val check (full split at final step if eval_batches == 0)
            mid_batches = train_cfg.eval_batches if train_cfg.eval_batches > 0 else (0 if step == train_cfg.steps else 48)
            val_metrics = evaluate_bpb(
                raw_model,
                splits.val,
                prior=prior_full if raw_model.needs_prior() else None,
                batch_size=train_cfg.batch_size,
                seq_len=train_cfg.seq_len,
                device=device,
                max_batches=mid_batches,
                amp_dtype=amp_dtype,
            )
            if val_metrics["bpb"] < best_val_bpb:
                best_val_bpb = val_metrics["bpb"]
                best_step = step
                if train_cfg.save_best:
                    torch.save(
                        {
                            "model_cfg": model_cfg.to_dict(),
                            "model_state_dict": raw_model.state_dict(),
                            "step": step,
                            "val_bpb": best_val_bpb,
                        },
                        best_path,
                    )

            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "train_bpb": round(train_bpb, 4),
                "val_bpb": round(val_metrics["bpb"], 4),
                "avg_patch_len": round(val_metrics["avg_patch_len"], 2),
                "active_compute_ratio": round(val_metrics["active_compute_ratio"], 3),
                "prior_gate_mean": round(val_metrics["prior_gate_mean"], 3),
                "eval_bytes_per_sec": round(val_metrics["eval_bytes_per_sec"], 1),
            }
            history.append(rec)
            print(
                f"  step {step:5d}/{train_cfg.steps} | "
                f"train_bpb={train_bpb:.4f} | val_bpb={val_metrics['bpb']:.4f} | "
                f"active={val_metrics['active_compute_ratio']*100:.1f}% | "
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
                    "best_val_bpb": best_val_bpb,
                    "best_step": best_step,
                    "history": history,
                    "total_train_bytes": total_train_bytes,
                    "elapsed_s": elapsed,
                    "rng_state": rng.bit_generator.state,
                },
                ckpt_path,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time = max(prev_elapsed + (time.perf_counter() - t_train_start), 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    # Load best checkpoint before final test evaluation if saved
    if train_cfg.save_best and best_path.exists():
        best_sd = torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"]
        raw_model.load_state_dict(best_sd)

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
        "model_cfg": model_cfg.to_dict(),
        "train_cfg": asdict(train_cfg),
        "size": size_info,
        "best_val_bpb": round(best_val_bpb, 4),
        "best_step": best_step,
        "final_val_bpb": history[-1]["val_bpb"],
        "test_bpb": round(test_metrics["bpb"], 4),
        "test_eval_bytes": int(test_metrics["eval_bytes"]),
        "avg_patch_len": round(test_metrics["avg_patch_len"], 2),
        "active_compute_ratio": round(test_metrics["active_compute_ratio"], 3),
        "prior_gate_mean": round(test_metrics["prior_gate_mean"], 3),
        "train_bytes_per_sec": round(total_train_bytes / total_train_time, 1),
        "eval_bytes_per_sec": round(test_metrics["eval_bytes_per_sec"], 1),
        "total_train_time_s": round(total_train_time, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "sample_text": sample_out,
        "history": history,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # Clean up intermediate rolling checkpoint once completed cleanly
    if ckpt_path.exists():
        ckpt_path.unlink()

    del model, raw_model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result
