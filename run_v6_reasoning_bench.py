"""EP-BitNet v6-Reasoner Track 1: Byte-Level Hard Reasoning Benchmark Suite.

Evaluates 5 parameter-matched (~3.6M, small 4L) pure-neural architectures (zero offline/episodic
priors) across 3 genuinely hard algorithmic reasoning tasks requiring multi-step latent computation:

  Task 1A: Multi-Hop Pointer Chasing in Real enwik8 Distractors (1-Hop, 2-Hop & 3-Hop Chain MQAR)
           - Directed graph edges `[a=k]` scattered across authentic enwik8 text (L=256 train, L=384 OOD).
           - 6 mixed queries per sequence (H1 + H2 + H3); zero-shortcut shuffled edges force true
             multi-step associative chaining through O(1) Delta fast-weight state S!
  Task 1B: Zero-Shortcut MSB-First Multi-Digit Carry-Chain Addition (5-digit & 6-digit OOD)
           - Standard left-to-right output with adversarial 50/50 Trigger vs Near-Miss cascading
             carry chains (e.g., 42815+37184=079999 vs 42815+37185=080000): identical prefixes,
             must propagate carry across 4-5 digits BEFORE emitting the very first output byte!
  Task 1C: Symbolic Register / Variable Program Execution (Mod-10 Compositional State Tracking)
           - Sequential variable assignments, mutations & overwrites (`a=3;b=7;c=a+b;a=c-b;...`,
             6-8 statements train -> 10-12 statements OOD) with live-register queries at the end.

Compares:
  1. V6_Pure_Base_R1_BF16       (V5.1 Delta-SSM baseline, R=1, no mHC)
  2. V6_Pure_mHC_R1_BF16        (+Module A Surprise-mHC, R=1)
  3. V6_Pure_LoopOnly_R2_BF16   (+Module B Shared-Weight Loop R=2, NO mHC)
  4. V6_Pure_Reasoner_R2_BF16   (+Module A mHC + Module B Loop R=2, 0 extra BitLinear weights!)
  5. V6_Pure_Reasoner_R2_BitNet (1.58-bit ternary + mHC + Loop R=2, ~1.1 MB neural weights!)
Plus test-time depth scaling (R=1 vs R=2 vs R=3) on the trained R=2 checkpoints!
"""

from __future__ import annotations

import argparse
import json
import string
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.bitlinear import model_size_report
from src.data import load_enwik8_splits
from src.model import EPBitNetModel, get_v6_configs
from src.train import cosine_lr, make_amp_ctx, resolve_amp, set_seed

KEYS36 = list(string.ascii_lowercase + string.digits)
PAD_BYTE = 0


# ===========================================================================
# Task 1A: Multi-Hop Pointer Chasing in Real enwik8 Distractors (1/2/3-Hop)
# ===========================================================================

def make_multihop_batch(
    enwik8_arr: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    eval_hop: int | None = None,  # None => mixed 2xH1 + 2xH2 + 2xH3; else 4 queries of eval_hop
    n_chains: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """Build (x, y, ans_mask, query_hops) for Multi-Hop Pointer Chasing buried in enwik8 text."""
    xs = np.full((batch_size, seq_len), PAD_BYTE, dtype=np.int64)
    ys = np.full((batch_size, seq_len), PAD_BYTE, dtype=np.int64)
    masks = np.zeros((batch_size, seq_len), dtype=np.float32)
    q_hops: List[int] = []

    max_src = len(enwik8_arr) - 1024
    for b in range(batch_size):
        # Sample n_chains * 4 unique 1-byte node IDs from 36 symbols (random baseline = 2.8%)
        pool = list(rng.choice(KEYS36, size=n_chains * 4, replace=False))
        chains = [pool[4 * c : 4 * c + 4] for c in range(n_chains)]
        edges = []
        for ch in chains:
            edges.append(f"[{ch[0]}={ch[1]}]")
            edges.append(f"[{ch[1]}={ch[2]}]")
            edges.append(f"[{ch[2]}={ch[3]}]")
        rng.shuffle(edges)

        # Build query suffix
        if eval_hop is None:
            hop_list = [1, 1, 2, 2, 3, 3]
            rng.shuffle(hop_list)
        else:
            hop_list = [eval_hop] * min(n_chains, 4)

        q_hops.append(hop_list[0])
        queries = []
        for qi, h_cnt in enumerate(hop_list):
            ch = chains[qi % n_chains]
            start_i = 0 if h_cnt == 3 else int(rng.integers(0, 4 - h_cnt))
            queries.append((f"|{h_cnt}:{ch[start_i]}=", str(ch[start_i + h_cnt])))

        edge_bytes = [e.encode("ascii") for e in edges]
        q_total_len = sum(len(qp) + len(qa) for qp, qa in queries)
        total_edge_len = sum(len(e) for e in edge_bytes)
        avail_dist = max(0, (seq_len + 1) - total_edge_len - q_total_len)
        n_gaps = len(edge_bytes) + 1
        base_gap = avail_dist // n_gaps
        rem_gap = avail_dist % n_gaps

        start_off = int(rng.integers(0, max_src))
        raw_d = enwik8_arr[start_off : start_off + avail_dist + 64].tolist()
        clean_d = [c if (32 <= c <= 122 and c not in (61, 91, 93, 124, 58)) else 32 for c in raw_d]

        buf = bytearray()
        d_ptr = 0
        for gi in range(len(edge_bytes)):
            glen = base_gap + (1 if gi < rem_gap else 0)
            buf.extend(clean_d[d_ptr : d_ptr + glen])
            d_ptr += glen
            buf.extend(edge_bytes[gi])
        buf.extend(clean_d[d_ptr : d_ptr + base_gap])

        ans_positions = []
        for qp, qa in queries:
            buf.extend(qp.encode("ascii"))
            ans_pos = len(buf) - 1  # position of '=' predicting qa!
            ans_positions.append(ans_pos)
            buf.extend(qa.encode("ascii"))

        seq = list(buf[: seq_len + 1])
        if len(seq) < seq_len + 1:
            seq.extend([PAD_BYTE] * (seq_len + 1 - len(seq)))
        xs[b] = seq[:-1]
        ys[b] = seq[1:]
        for p in ans_positions:
            if p < seq_len:
                masks[b, p] = 1.0

    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(ys).to(device),
        torch.from_numpy(masks).to(device),
        q_hops,
    )


# ===========================================================================
# Task 1B: Zero-Shortcut MSB-First Carry-Chain Addition (50/50 Trigger vs Near-Miss)
# ===========================================================================

def make_carry_arith_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    n_digits: int = 5,
    mode: str = "mixed",  # "mixed", "rand", "adversarial" (50/50 trigger vs near-miss!)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """MSB-first addition `ADD:42815+37185=080000\\n` with ZERO carry shortcut!"""
    xs = np.full((batch_size, seq_len), PAD_BYTE, dtype=np.int64)
    ys = np.full((batch_size, seq_len), PAD_BYTE, dtype=np.int64)
    masks = np.zeros((batch_size, seq_len), dtype=np.float32)
    metas: List[int] = []

    lo = 10 ** (n_digits - 1)
    hi = 10 ** n_digits
    for b in range(batch_size):
        use_adv = (mode == "adversarial") or (mode == "mixed" and rng.random() < 0.5)
        if use_adv:
            trigger = bool(rng.random() < 0.5)
            metas.append(1 if trigger else 0)
            a_digs = [int(rng.integers(1, 9))]
            b_digs = [int(rng.integers(1, 9))]
            chain_len = int(rng.integers(max(2, n_digits - 2), n_digits))
            for idx in range(1, n_digits):
                if idx >= n_digits - chain_len and idx < n_digits - 1:
                    da = int(rng.integers(0, 10))
                    db = 9 - da
                elif idx == n_digits - 1:
                    if trigger:
                        da = int(rng.integers(1, 10))
                        db = int(rng.integers(10 - da, 10))
                    else:
                        # Near-miss: rightmost digits sum to 8 or 9 (NO carry!)
                        da = int(rng.integers(0, 10))
                        db = int(rng.integers(max(0, 8 - da), 10 - da))
                else:
                    da = int(rng.integers(0, 10))
                    db = int(rng.integers(0, 10))
                a_digs.append(da)
                b_digs.append(db)
            a = int("".join(str(d) for d in a_digs))
            b_num = int("".join(str(d) for d in b_digs))
        else:
            metas.append(2)
            a = int(rng.integers(lo, hi))
            b_num = int(rng.integers(lo, hi))

        ans = a + b_num
        prompt = f"ADD:{a:0{n_digits}d}+{b_num:0{n_digits}d}="
        ans_str = f"{ans:0{n_digits + 1}d}\n"
        full = (prompt + ans_str).encode("ascii")
        ans_start = len(prompt)

        seq = list(full[: seq_len + 1])
        if len(seq) < seq_len + 1:
            seq.extend([PAD_BYTE] * (seq_len + 1 - len(seq)))
        xs[b] = seq[:-1]
        ys[b] = seq[1:]
        for p in range(ans_start - 1, min(ans_start - 1 + n_digits + 1, seq_len)):
            masks[b, p] = 1.0

    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(ys).to(device),
        torch.from_numpy(masks).to(device),
        metas,
    )


# ===========================================================================
# Task 1C: Symbolic Register Program Execution (Mod-10 Compositional State Machine)
# ===========================================================================

VARS = list("abcdefghkmnp")


def make_state_program_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    n_stmts_range: Tuple[int, int] = (6, 8),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """Byte-level mod-10 register program: `a=3;b=7;c=a+b;a=c-b;d=a+c;?=d>0;?=a>3;`."""
    xs = np.full((batch_size, seq_len), PAD_BYTE, dtype=np.int64)
    ys = np.full((batch_size, seq_len), PAD_BYTE, dtype=np.int64)
    masks = np.zeros((batch_size, seq_len), dtype=np.float32)
    depths: List[int] = []

    for b in range(batch_size):
        n_stmts = int(rng.integers(n_stmts_range[0], n_stmts_range[1] + 1))
        depths.append(n_stmts)
        chosen = list(rng.choice(VARS, size=5, replace=False))
        env: Dict[str, int] = {}
        stmts: List[str] = []

        # Initialize 3 base registers with single digits 0..9
        for v in chosen[:3]:
            val = int(rng.integers(0, 10))
            env[v] = val
            stmts.append(f"{v}={val};")

        defined = list(chosen[:3])
        last_written = list(chosen[:3])
        for si in range(3, n_stmts):
            if si < 5 and len(defined) < len(chosen):
                dst = chosen[len(defined)]
            else:
                dst = str(chosen[int(rng.integers(0, len(defined)))])
            op = int(rng.integers(0, 3))
            if op == 0:
                v1, v2 = rng.choice(defined, size=2, replace=True)
                env[dst] = (env[str(v1)] + env[str(v2)]) % 10
                stmts.append(f"{dst}={v1}+{v2};")
            elif op == 1:
                v1, v2 = rng.choice(defined, size=2, replace=True)
                env[dst] = (env[str(v1)] - env[str(v2)]) % 10
                stmts.append(f"{dst}={v1}-{v2};")
            else:
                v1 = str(rng.choice(defined))
                c = int(rng.integers(1, 9))
                if rng.random() < 0.5:
                    env[dst] = (env[v1] + c) % 10
                    stmts.append(f"{dst}={v1}+{c};")
                else:
                    env[dst] = (env[v1] - c) % 10
                    stmts.append(f"{dst}={v1}-{c};")
            if dst not in defined:
                defined.append(dst)
            if dst in last_written:
                last_written.remove(dst)
            last_written.append(dst)

        # Query the 3 most recently mutated variables (forces tracking full dependency graph & overwrites!)
        q_vars = last_written[-3:]
        rng.shuffle(q_vars)
        buf = bytearray("".join(stmts).encode("ascii"))
        ans_positions = []
        for qv in q_vars:
            buf.extend(f"?{qv}=".encode("ascii"))
            ans_positions.append(len(buf) - 1)
            buf.extend(f"{env[qv]};".encode("ascii"))

        seq = list(buf[: seq_len + 1])
        if len(seq) < seq_len + 1:
            seq.extend([PAD_BYTE] * (seq_len + 1 - len(seq)))
        xs[b] = seq[:-1]
        ys[b] = seq[1:]
        for p in ans_positions:
            if p < seq_len:
                masks[b, p] = 1.0

    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(ys).to(device),
        torch.from_numpy(masks).to(device),
        depths,
    )


# ===========================================================================
# Unified Masked Trainer & Exact-Match Evaluator (with Test-Time R=1/2/3 Sweep!)
# ===========================================================================

@torch.no_grad()
def eval_reasoning_exact_match(
    model: EPBitNetModel,
    batch_fn,
    n_batches: int,
    device: torch.device,
    amp_dtype,
    num_loops: int | None = None,
) -> Dict[str, float]:
    """Evaluate exact-match accuracy (ALL answer bytes in a sequence simultaneously correct) & per-answer byte_acc."""
    model.eval()
    amp_ctx = make_amp_ctx(device, amp_dtype)
    total_seq = 0
    exact_seq = 0
    total_bytes = 0
    correct_bytes = 0

    for _ in range(n_batches):
        x, y, mask, _ = batch_fn()
        with amp_ctx:
            if num_loops is not None:
                logits, _ = model(x, num_loops=num_loops)
            else:
                logits, _ = model(x)
        preds = logits.argmax(dim=-1)
        m_bool = mask > 0.5
        match = (preds == y) | (~m_bool)
        seq_ok = match.all(dim=1)

        total_seq += x.size(0)
        exact_seq += int(seq_ok.sum().item())
        total_bytes += int(m_bool.sum().item())
        correct_bytes += int(((preds == y) & m_bool).sum().item())

    return {
        "exact_acc": round(exact_seq / max(total_seq, 1), 4),
        "byte_acc": round(correct_bytes / max(total_bytes, 1), 4),
        "n_samples": total_seq,
    }


def run_task(
    task_name: str,
    model_names: List[str],
    train_batch_fn,
    eval_specs: Dict[str, Tuple],
    steps: int,
    lr: float,
    device: torch.device,
    out_dir: Path,
    scale: str = "small",
    seed: int = 42,
    use_triton: bool = True,
    resume: bool = True,
) -> Dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = get_v6_configs(scale)
    amp_dtype, use_scaler = resolve_amp(device, "auto")
    amp_ctx = make_amp_ctx(device, amp_dtype)
    results = {}

    for mname in model_names:
        json_path = out_dir / f"{task_name}_{mname}.json"
        if resume and json_path.exists():
            print(f"[RESUME] Skipping completed {task_name}/{mname}", flush=True)
            with open(json_path, "r", encoding="utf-8") as f:
                results[mname] = json.load(f)
            continue

        cfg = cfgs[mname]
        set_seed(seed)
        rng_tr = np.random.default_rng(seed + 101)
        model = EPBitNetModel(cfg).to(device)
        size_info = model_size_report(model)

        if use_triton and device.type == "cuda":
            try:
                from gpu_triton import accelerate_v5_model
                accelerate_v5_model(model, mode="train", dot_precision="tf32")
            except Exception as exc:
                print(f"[triton] fallback: {exc}", flush=True)

        base_lr = lr * (1.25 if cfg.use_bitlinear else 1.0)
        min_lr = base_lr * 0.05
        warmup = max(50, steps // 15)
        opt = torch.optim.AdamW(
            model.parameters(), lr=base_lr, weight_decay=0.02, betas=(0.9, 0.95), fused=(device.type == "cuda")
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        print(
            f"\n[Track1 | {task_name}] {mname} | Params={size_info['total_params_m']:.2f}M "
            f"({size_info['packed_size_mb']:.2f} MB) | R={cfg.reasoning_loops} | mHC={cfg.use_mhc} | "
            f"Bit1.58={cfg.use_bitlinear} | steps={steps}",
            flush=True,
        )
        t0 = time.perf_counter()
        curve = []
        eval_every = max(200, steps // 5)
        snap_key = list(eval_specs.keys())[min(1, len(eval_specs) - 1)]

        for step in range(1, steps + 1):
            model.train()
            lr_now = cosine_lr(step - 1, steps, base_lr, min_lr, warmup)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            x, y, mask, _ = train_batch_fn(rng_tr)
            m_flat = mask.reshape(-1)
            denom = m_flat.sum().clamp(min=1.0)

            with amp_ctx:
                logits, _ = model(x)
                ce_per = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1), reduction="none")
                loss = (ce_per * m_flat).sum() / denom
                total_loss = loss
                loop_lgs = getattr(model, "_last_loop_logits", None)
                if cfg.loop_aux_loss_weight > 0.0 and loop_lgs:
                    l_aux = sum(
                        (F.cross_entropy(lg.reshape(-1, 256).float(), y.reshape(-1), reduction="none") * m_flat).sum() / denom
                        for lg in loop_lgs
                    ) / float(len(loop_lgs))
                    total_loss = total_loss + cfg.loop_aux_loss_weight * l_aux
                    model._last_loop_logits = []

            if use_scaler:
                scaler.scale(total_loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if step % eval_every == 0 or step == steps:
                fn_fac, n_ev = eval_specs[snap_key]
                ev_rng = np.random.default_rng(7777)
                snap = eval_reasoning_exact_match(model, lambda: fn_fac(ev_rng), max(4, n_ev // 4), device, amp_dtype)
                elapsed = time.perf_counter() - t0
                curve.append({
                    "step": step,
                    "loss": round(float(loss.item()), 4),
                    "snap_exact_acc": snap["exact_acc"],
                    "snap_byte_acc": snap["byte_acc"],
                    "t_s": round(elapsed, 1),
                })
                print(
                    f"  step {step:4d}/{steps} | ans_ce={loss.item():.4f} | "
                    f"{snap_key}: exact={snap['exact_acc']*100:5.1f}% byte={snap['byte_acc']*100:5.1f}% | t={elapsed:.1f}s",
                    flush=True,
                )

        # Full deterministic evaluation across ALL splits (ID + OOD) AND Test-Time Depth Scaling (R=1/2/3)!
        eval_res: Dict[str, dict] = {}
        loop_sweeps = [1, 2, 3] if cfg.reasoning_loops >= 2 else [1]
        for ev_label, (fn_fac, n_ev) in eval_specs.items():
            eval_res[ev_label] = {}
            for r_test in loop_sweeps:
                ev_rng = np.random.default_rng(90000 + sum(ord(c) for c in ev_label))
                ev_m = eval_reasoning_exact_match(model, lambda: fn_fac(ev_rng), n_ev, device, amp_dtype, num_loops=r_test)
                eval_res[ev_label][f"R{r_test}"] = ev_m
            r_def = f"R{cfg.reasoning_loops}"
            summary_str = " | ".join(
                f"R={r}: {eval_res[ev_label][f'R{r}']['byte_acc']*100:5.1f}%B/{eval_res[ev_label][f'R{r}']['exact_acc']*100:5.1f}%E"
                for r in loop_sweeps
            )
            print(f"  [EVAL {ev_label:20s}] {summary_str}", flush=True)

        res = {
            "task": task_name,
            "model": mname,
            "scale": scale,
            "size": size_info,
            "steps": steps,
            "train_time_s": round(time.perf_counter() - t0, 2),
            "eval": eval_res,
            "curve": curve,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        results[mname] = res

        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet v6-Reasoner Track 1 Hard Reasoning Benchmark")
    parser.add_argument("--tasks", nargs="+", default=["multihop", "carry_arith", "state_prog"])
    parser.add_argument("--scale", type=str, default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/v6_reasoner/part1_reasoning")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = not args.no_resume

    models = [
        "V6_Pure_Base_R1_BF16",
        "V6_Pure_mHC_R1_BF16",
        "V6_Pure_LoopOnly_R2_BF16",
        "V6_Pure_Reasoner_R2_BF16",
        "V6_Pure_Reasoner_R2_BitNet",
    ]

    all_summary: Dict[str, dict] = {}
    splits = load_enwik8_splits(ROOT / "data", train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)

    if "multihop" in args.tasks:
        all_summary["multihop"] = run_task(
            task_name="multihop",
            model_names=models,
            train_batch_fn=lambda rng: make_multihop_batch(splits.train, 48, 160, rng, device, eval_hop=None, n_chains=3),
            eval_specs={
                "ID_1hop_L160": (lambda rng: make_multihop_batch(splits.test, 48, 160, rng, device, eval_hop=1, n_chains=3), 12),
                "ID_2hop_L160": (lambda rng: make_multihop_batch(splits.test, 48, 160, rng, device, eval_hop=2, n_chains=3), 12),
                "ID_3hop_L160": (lambda rng: make_multihop_batch(splits.test, 48, 160, rng, device, eval_hop=3, n_chains=3), 12),
                "OOD_3hop_L256": (lambda rng: make_multihop_batch(splits.test, 48, 256, rng, device, eval_hop=3, n_chains=4), 12),
            },
            steps=2200,
            lr=2.5e-3,
            device=device,
            out_dir=out_dir,
            scale=args.scale,
            seed=args.seed,
            resume=resume,
        )

    if "carry_arith" in args.tasks:
        all_summary["carry_arith"] = run_task(
            task_name="carry_arith",
            model_names=models,
            train_batch_fn=lambda rng: make_carry_arith_batch(96, 32, rng, device, n_digits=5, mode="mixed"),
            eval_specs={
                "ID_5dig_rand": (lambda rng: make_carry_arith_batch(64, 32, rng, device, n_digits=5, mode="rand"), 16),
                "ID_5dig_adv": (lambda rng: make_carry_arith_batch(64, 32, rng, device, n_digits=5, mode="adversarial"), 16),
                "OOD_6dig_adv": (lambda rng: make_carry_arith_batch(64, 32, rng, device, n_digits=6, mode="adversarial"), 16),
            },
            steps=2200,
            lr=2.0e-3,
            device=device,
            out_dir=out_dir,
            scale=args.scale,
            seed=args.seed,
            resume=resume,
        )

    if "state_prog" in args.tasks:
        all_summary["state_prog"] = run_task(
            task_name="state_prog",
            model_names=models,
            train_batch_fn=lambda rng: make_state_program_batch(64, 96, rng, device, n_stmts_range=(2, 6)),
            eval_specs={
                "ID_4to6_stmts": (lambda rng: make_state_program_batch(48, 96, rng, device, n_stmts_range=(4, 6)), 12),
                "OOD_7to9_stmts": (lambda rng: make_state_program_batch(48, 128, rng, device, n_stmts_range=(7, 9)), 12),
            },
            steps=2000,
            lr=2.5e-3,
            device=device,
            out_dir=out_dir,
            scale=args.scale,
            seed=args.seed,
            resume=resume,
        )

    summary_path = out_dir / "track1_reasoning_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2)
    print(f"\n[DONE] Saved Track 1 summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
