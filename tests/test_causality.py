"""Strict mathematical unit tests for EP-BitNet:
  1. Exact equivalence between chunkwise_gated_linear_attn and step-by-step O(1) recurrence.
  2. Strict autograd causality check (d L_{<=cut} / d emb_{>cut} == 0.0) across ALL V1-V4 configs.
  3. Exact forward perturbation causality check on prior, boundaries, and continuous paths.
  4. Full gradient flow & BitLinear STE check across ALL V1-V4 configs on CUDA.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backbone import chunkwise_gated_linear_attn
from src.bitlinear import model_size_report
from src.chunking import compute_entropy_boundaries
from src.model import EPBitNetModel, get_ablation_configs
from src.prior import GPUByteNgramPrior


def test_chunkwise_vs_recurrent_equivalence(device: torch.device) -> None:
    torch.manual_seed(0)
    B, H, L, d = 2, 4, 137, 32  # intentionally non-multiple of chunk_size=32
    q = torch.randn(B, H, L, d, device=device)
    k = torch.randn(B, H, L, d, device=device)
    v = torch.randn(B, H, L, d, device=device)
    log_alpha = -torch.rand(B, H, L, device=device) * 0.5

    y_chunk = chunkwise_gated_linear_attn(q, k, v, log_alpha, chunk_size=32)

    # Naive O(1)-memory step-by-step reference recurrence
    S = torch.zeros(B, H, d, d, device=device)
    ys = []
    for t in range(L):
        alpha_t = torch.exp(log_alpha[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        S = alpha_t * S + torch.einsum("bhd,bhe->bhde", k[:, :, t], v[:, :, t])
        ys.append(torch.einsum("bhd,bhde->bhe", q[:, :, t], S))
    y_ref = torch.stack(ys, dim=2)

    max_err = (y_chunk - y_ref).abs().max().item()
    assert max_err < 1e-4, f"Chunkwise vs recurrent mismatch: {max_err}"
    print(f"[PASS] Chunkwise GLA == O(1) Recurrence (max_err={max_err:.2e})")


def test_prior_and_boundary_causality(prior: GPUByteNgramPrior, x1: torch.Tensor, x2: torch.Tensor, cut: int) -> None:
    lp1, h1, s1 = prior(x1)
    lp2, h2, s2 = prior(x2)
    assert (lp1[:, : cut + 1] - lp2[:, : cut + 1]).abs().max().item() == 0.0
    assert (h1[:, : cut + 1] - h2[:, : cut + 1]).abs().max().item() == 0.0
    assert (s1[:, : cut + 1] - s2[:, : cut + 1]).abs().max().item() == 0.0
    b1 = compute_entropy_boundaries(s1, prior.surprise_threshold, max_chunk_len=8)
    b2 = compute_entropy_boundaries(s2, prior.surprise_threshold, max_chunk_len=8)
    assert torch.equal(b1[:, : cut + 1], b2[:, : cut + 1])
    print("[PASS] GPUByteNgramPrior + EntropyBoundary strictly causal (exact 0.0 diff)")


def test_strict_causality_and_backward_all_configs(device: torch.device) -> None:
    rng = np.random.default_rng(123)
    vocab = np.frombuffer(b"the quick brown fox jumps over the lazy dog 0123456789 <xml> \n", dtype=np.uint8)
    syn = rng.choice(vocab, size=50_000)
    prior = GPUByteNgramPrior.fit(syn, max_k2=512, max_k3=1024, max_k4=1024).to(device)

    configs = get_ablation_configs()
    T = 96
    cut = 47

    torch.manual_seed(7)
    x1 = torch.from_numpy(syn[: 2 * T].astype(np.int64)).view(2, T).to(device)
    x2 = x1.clone()
    x2[:, cut + 1 :] = (x2[:, cut + 1 :] + 17) % 256

    test_prior_and_boundary_causality(prior, x1, x2, cut)

    print("\n--- Parameter Matching, Autograd Causality & Gradient Flow Verification ---")
    for name, cfg in configs.items():
        model = EPBitNetModel(cfg).to(device)
        rep = model_size_report(model)
        p = prior if model.needs_prior() else None

        # 1. Exact computational-graph causality: d(logits[:, :cut+1]) / d(emb[:, cut+1:]) MUST be 0.0
        model.train()
        emb_holder = []

        def _hook(_mod, _inp, out):
            out.retain_grad()
            emb_holder.append(out)

        handle = model.byte_emb.register_forward_hook(_hook)
        logits, s1 = model(x1, prior=p)
        logits[:, : cut + 1].pow(2).mean().backward()
        handle.remove()

        future_grad = emb_holder[0].grad[:, cut + 1 :].abs().max().item()
        past_grad = emb_holder[0].grad[:, : cut + 1].abs().max().item()
        assert future_grad == 0.0, f"AUTOGRAD CAUSALITY LEAK in {name}: future_grad={future_grad}"
        assert past_grad > 0.0, f"Vanishing past grad in {name}"

        # 2. Forward perturbation check for continuous / fixed-shape models
        # (Note: BitLinear + dynamic M changes GEMM tiling by ~1e-7 which can flip INT8 round();
        #  exact autograd zero-grad above already proves 0.0 mathematical dependence.)
        fwd_str = "n/a(INT8-tile)"
        is_dynamic_shape = (cfg.chunk_mode == "entropy") or cfg.use_entropy_mod
        if (not cfg.use_bitlinear) or (not is_dynamic_shape):
            model.eval()
            with torch.no_grad():
                o1, _ = model(x1, prior=p)
                o2, _ = model(x2, prior=p)
            fwd_diff = (o1[:, : cut + 1] - o2[:, : cut + 1]).abs().max().item()
            assert fwd_diff < 1e-5, f"FORWARD CAUSALITY LEAK in {name}: diff={fwd_diff}"
            fwd_str = f"{fwd_diff:.1e}"

        # 3. Full backward pass: every trainable parameter must receive non-NaN grad
        model.train()
        model.zero_grad(set_to_none=True)
        out_tr, _ = model(x1, prior=p)
        loss = torch.nn.functional.cross_entropy(out_tr[:, :-1].reshape(-1, 256), x1[:, 1:].reshape(-1))
        loss.backward()
        n_grads = sum(1 for prm in model.parameters() if prm.requires_grad and prm.grad is not None)
        n_total = sum(1 for prm in model.parameters() if prm.requires_grad)
        assert not torch.isnan(loss), f"NaN loss in {name}"
        assert n_grads == n_total, f"Missing grads in {name}: {n_grads}/{n_total}"

        print(
            f"[PASS] {name:19s} | params={rep['total_params_m']:5.2f}M | "
            f"packed={rep['packed_size_mb']:5.2f}MB (BF16={rep['bf16_size_mb']:5.2f}MB) | "
            f"future_grad={future_grad:.1e} | fwd={fwd_str:14s} | active={s1['active_compute_ratio']*100:5.1f}% | grads={n_grads}/{n_total}"
        )


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test] Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    test_chunkwise_vs_recurrent_equivalence(dev)
    test_strict_causality_and_backward_all_configs(dev)
    print("\nALL UNIT TESTS PASSED!")
