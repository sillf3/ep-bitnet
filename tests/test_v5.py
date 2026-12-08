"""Automated V5-Hippocampus verification suite:
  1. OnlineEpisodicPrior: strict causality, exact normalization, wrap-around ring-buffer step() == forward(), 1-shot UTF-8 recall
  2. chunkwise_gated_delta_rule & SurpriseGatedDeltaMixer: exact WY-transform == step() (L=85, C=32), exact Delta overwrite, causality
  3. Full V5 EPBitNetModel configs: future_grad == 0.0, 100% finite grads, forward == forward_step, 32-bit AC bit-exact round-trip
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.compress import compress_and_verify_lossless
from src.hippocampus import (
    OnlineEpisodicPrior,
    SurpriseGatedDeltaMixer,
    chunkwise_gated_delta_rule,
)
from src.model import EPBitNetModel, get_v5_configs
from src.prior import CompactByteNgramPrior


def make_tiny_static_prior(device: torch.device) -> CompactByteNgramPrior:
    rng = np.random.default_rng(123)
    corpus = b"The quick brown fox jumps over the lazy dog. <page><title>Wikipedia</title></page>\n" * 600
    noise = rng.integers(32, 126, size=8000, dtype=np.uint8).tobytes()
    arr = np.frombuffer(corpus + noise, dtype=np.uint8).copy()
    return CompactByteNgramPrior.fit(arr, max_k2=512, max_k3=512, max_k4=512, top_k=12).to(device)


def test_online_episodic_prior(device: torch.device) -> None:
    print("\n=== [1/3] Testing OnlineEpisodicPrior ===")
    torch.manual_seed(0)

    # Test both non-wrap (T=80, W=128) and ring wrap-around (T=80, W=32)!
    for W in (128, 32):
        epi = OnlineEpisodicPrior(window=W, decay=0.99).to(device)
        text = ("Alpha=7391; Beta=4820; " + "你好世界人工智能海马体记忆 " * 3 + "Alpha=7391;").encode("utf-8")
        x0 = torch.tensor(list(text[:80]), dtype=torch.long, device=device)
        x1 = torch.randint(0, 256, (80,), dtype=torch.long, device=device)
        x = torch.stack([x0, x1], dim=0)  # (2, 80)

        # 1a. Strict causality: mutate t >= 40 -> t < 40 must be bit-identical
        x_mut = x.clone()
        x_mut[:, 40:] = (x_mut[:, 40:] + 37) % 256
        lp_a, ent_a, surp_a = epi(x)
        lp_b, ent_b, surp_b = epi(x_mut)
        assert float((lp_a[:, :40] - lp_b[:, :40]).abs().max().item()) == 0.0, "Episodic log_p leaked future!"
        assert float((ent_a[:, :40] - ent_b[:, :40]).abs().max().item()) == 0.0, "Episodic entropy leaked future!"
        assert float((surp_a[:, :40] - surp_b[:, :40]).abs().max().item()) == 0.0, "Episodic surprise leaked future!"

        # 1b. Exact probability normalization
        sum_err = float((torch.exp(lp_a).sum(dim=-1) - 1.0).abs().max().item())
        assert sum_err < 1e-5, f"Normalization error {sum_err}"

        # 1c. Exact forward() == step() (including ring-buffer eviction when T > W!)
        ef_par = epi.normalized_entropy_features(ent_a, surp_a)
        st = epi.init_step_state(x.size(0), device)
        max_lp_err = 0.0
        max_ef_err = 0.0
        for t in range(x.size(1)):
            lp_t, ent_t, surp_t, ef_t = epi.step(x[:, t], st)
            max_lp_err = max(max_lp_err, float((lp_t - lp_a[:, t]).abs().max().item()))
            max_ef_err = max(max_ef_err, float((ef_t - ef_par[:, t]).abs().max().item()))
        assert max_lp_err < 1e-5, f"W={W} step vs forward log_p err={max_lp_err}"
        assert max_ef_err < 1e-5, f"W={W} step vs forward e_feat err={max_ef_err}"
        print(f"  [PASS] OnlineEpisodicPrior (W={W:3d}, state={epi.state_memory_bytes(1)/1024:.1f} KB): "
              f"norm_err={sum_err:.1e} | step_lp_err={max_lp_err:.1e} | step_ef_err={max_ef_err:.1e}")

    # 1d. 1-shot verbatim Chinese UTF-8 recall test
    epi_zh = OnlineEpisodicPrior(window=512, decay=0.998).to(device)
    phrase = "电子科技大学信息与通信工程学院海马体记忆系统".encode("utf-8")
    seq = torch.tensor(list(phrase + b" --- " + phrase), dtype=torch.long, device=device).unsqueeze(0)
    _, _, surp = epi_zh(seq)
    n_p = len(phrase)
    first_bpb = float(surp[0, 6:n_p].mean().item())
    second_bpb = float(surp[0, n_p + 5 + 6:].mean().item())
    assert second_bpb < 0.6 and second_bpb < first_bpb * 0.25, f"1-shot recall weak: {first_bpb:.2f} -> {second_bpb:.2f}"
    print(f"  [PASS] 1-shot Chinese UTF-8 verbatim recall: 1st pass={first_bpb:.2f} bits -> 2nd pass={second_bpb:.2f} bits")


def test_gated_delta_rule(device: torch.device) -> None:
    print("\n=== [2/3] Testing chunkwise_gated_delta_rule & SurpriseGatedDeltaMixer ===")
    torch.manual_seed(42)

    # 2a. Exact overwrite property: write (k, v1), overwrite (k, v2) with eta=1, alpha=1 -> exact v2!
    B, H, d = 1, 2, 16
    k_vec = F.normalize(torch.randn(B, H, d, device=device), p=2, dim=-1)
    k_orth = F.normalize(torch.randn(B, H, d, device=device), p=2, dim=-1)
    k_orth = F.normalize(k_orth - (k_orth * k_vec).sum(-1, keepdim=True) * k_vec, p=2, dim=-1)
    v1 = torch.randn(B, H, d, device=device)
    v2 = torch.randn(B, H, d, device=device)
    v_orth = torch.randn(B, H, d, device=device)

    # Sequence of 4 steps: write (k, v1), write (k_orth, v_orth), overwrite (k, v2), query k_orth
    k_seq = torch.stack([k_vec, k_orth, k_vec, k_orth], dim=2)
    q_seq = torch.stack([k_vec, k_orth, k_vec, k_orth], dim=2)
    v_seq = torch.stack([v1, v_orth, v2, torch.zeros_like(v_orth)], dim=2)
    la_seq = torch.zeros(B, H, 4, device=device)
    eta_seq = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]], device=device).expand(B, H, 4)

    y_ov = chunkwise_gated_delta_rule(q_seq, k_seq, v_seq, la_seq, eta_seq, chunk_size=2)
    err_v2 = float((y_ov[:, :, 2] - v2).abs().max().item())
    err_orth = float((y_ov[:, :, 3] - v_orth).abs().max().item())
    assert err_v2 < 1e-5, f"Delta overwrite error {err_v2}"
    assert err_orth < 1e-5, f"Orthogonal memory corruption {err_orth}"
    print(f"  [PASS] Exact Delta overwrite: overwrite_err={err_v2:.1e} | orthogonal_retention_err={err_orth:.1e}")

    # 2b. Chunkwise WY-transform == single-step O(1) recurrence on non-multiple length L=85, C=32
    mixer = SurpriseGatedDeltaMixer(
        dim=64, n_heads=4, use_bitlinear=False, use_entropy_film=True, ent_dim=6, chunk_size=32, single_norm=True
    ).to(device).eval()
    x = torch.randn(2, 85, 64, device=device)
    ef = torch.randn(2, 85, 6, device=device)
    with torch.no_grad():
        y_par = mixer(x, e_feat=ef)
        st = mixer.init_state(2, device, x.dtype)
        ys = []
        for t in range(85):
            yt, st = mixer.step(x[:, t], st, e_feat_t=ef[:, t])
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)
    step_err = float((y_par - y_seq).abs().max().item())
    assert step_err < 1e-4, f"DeltaMixer chunkwise vs step err={step_err}"
    print(f"  [PASS] SurpriseGatedDeltaMixer (L=85, C=32): chunkwise vs step max_err={step_err:.2e}")

    # 2c. Strict causality gradient check
    mixer.train()
    x_req = torch.randn(2, 48, 64, device=device, requires_grad=True)
    y_c = mixer(x_req, e_feat=torch.randn(2, 48, 6, device=device))
    y_c[:, :20, :].sum().backward()
    fut_grad = float(x_req.grad[:, 20:, :].abs().max().item())
    assert fut_grad == 0.0, f"DeltaMixer leaked future grad={fut_grad}"
    print(f"  [PASS] SurpriseGatedDeltaMixer strict causality: future_grad={fut_grad:.1e}")


def test_v5_models_end_to_end(device: torch.device) -> None:
    print("\n=== [3/3] Testing Full V5-Hippocampus Models (Causality + Step + Bit-Exact AC) ===")
    static_prior = make_tiny_static_prior(device)
    v5_cfgs = get_v5_configs(scale="small6")

    for name, cfg in v5_cfgs.items():
        cfg.d_model = 64
        cfg.n_layers = 4
        cfg.n_heads = 4
        cfg.episodic_window = 64
        model = EPBitNetModel(cfg).to(device)
        pr = static_prior if model.needs_prior() else None

        # 3a. Strict causality + 100% finite parameter gradients
        model.train()
        x = torch.randint(0, 256, (2, 48), device=device)
        model.zero_grad(set_to_none=True)
        h_hook_grad = {}

        def _save_grad(g):
            h_hook_grad["g"] = g.detach()

        def _fwd_hook(m, inp, out):
            out.register_hook(_save_grad)

        handle = model.byte_emb.register_forward_hook(_fwd_hook)
        logits, stats = model(x, prior=pr)
        handle.remove()
        loss = logits[:, :20, :].sum()
        loss.backward()
        fut_grad = float(h_hook_grad["g"][:, 20:, :].abs().max().item())
        assert fut_grad == 0.0, f"{name} leaked future_grad={fut_grad}"

        # Full loss finite gradient check
        model.zero_grad(set_to_none=True)
        logits2, _ = model(x, prior=pr)
        y = torch.randint(0, 256, (2, 48), device=device)
        tot_loss = F.cross_entropy(logits2.reshape(-1, 256), y.reshape(-1))
        if getattr(model, "_last_neural_logits", None) is not None:
            tot_loss = tot_loss + 0.5 * F.cross_entropy(model._last_neural_logits.reshape(-1, 256), y.reshape(-1))
            model._last_neural_logits = None
        tot_loss.backward()
        n_finite = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
        n_total = sum(1 for p in model.parameters())
        assert n_finite == n_total, f"{name}: finite grads {n_finite}/{n_total}"

        # 3b. Streaming forward_step == forward equivalence
        model.eval()
        x_eval = torch.randint(0, 256, (1, 72), device=device)  # > episodic_window=64 to stress wrap-around!
        with torch.no_grad():
            l_par, _ = model(x_eval, prior=pr)
            st = model.init_inference_state(1, device, torch.float32, prior=pr)
            l_steps = []
            for t in range(x_eval.size(1)):
                lt, st = model.forward_step(x_eval[:, t], st, prior=pr)
                l_steps.append(lt)
            l_seq = torch.stack(l_steps, dim=1)

            # Second deterministic run check
            st2 = model.init_inference_state(1, device, torch.float32, prior=pr)
            l_steps2 = []
            for t in range(x_eval.size(1)):
                lt2, st2 = model.forward_step(x_eval[:, t], st2, prior=pr)
                l_steps2.append(lt2)
            det_err = float((l_seq - torch.stack(l_steps2, dim=1)).abs().max().item())

        max_err = float((l_par - l_seq).abs().max().item())
        t0_err = float((l_par[:, 0] - l_seq[:, 0]).abs().max().item())
        bpb_par = float(F.cross_entropy(l_par[:, :-1].reshape(-1, 256), x_eval[:, 1:].reshape(-1)).item() / math.log(2))
        bpb_seq = float(F.cross_entropy(l_seq[:, :-1].reshape(-1, 256), x_eval[:, 1:].reshape(-1)).item() / math.log(2))
        bpb_diff = abs(bpb_par - bpb_seq)

        if cfg.use_bitlinear:
            assert t0_err < 1e-4 and bpb_diff < 5e-3 and det_err == 0.0, (
                f"{name} BitNet step mismatch: t0={t0_err}, bpb_diff={bpb_diff}, det={det_err}"
            )
            step_msg = f"t0={t0_err:.1e}, bpb_diff={bpb_diff:.1e}, det={det_err:.1e}"
        else:
            assert max_err < 2e-4 and det_err == 0.0, f"{name} step mismatch: max_err={max_err}"
            step_msg = f"max_err={max_err:.2e}, det={det_err:.1e}"

        print(f"  [PASS] {name:34s} | fut_grad={fut_grad:.1e} | grads={n_finite}/{n_total} | step({step_msg})")

    # 3c. Bit-exact 32-bit streaming arithmetic coding round-trip for V5_Hippocampus_BitNet & ZeroStatic
    payload = ("V5 Hippocampus test! 电子科技大学海马体记忆系统 Alpha=7391 -> Alpha=7391!").encode("utf-8")
    for test_name in ("V5_Hippocampus_BitNet", "V5_Hippocampus_ZeroStatic"):
        cfg = get_v5_configs(scale="small6")[test_name]
        cfg.d_model = 64
        cfg.n_layers = 4
        cfg.n_heads = 4
        cfg.episodic_window = 64
        m = EPBitNetModel(cfg).to(device).eval()
        pr = static_prior if m.needs_prior() else None
        res = compress_and_verify_lossless(m, pr, payload, device)
        assert res["exact_lossless"], f"AC round-trip failed for {test_name}!"
        print(
            f"  [PASS] 32-bit AC bit-exact round-trip ({test_name}): "
            f"{len(payload)} B -> {res['ep_bitnet_bytes']} B ({res['ep_bitnet_bpb']:.3f} BPB)"
        )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running V5-Hippocampus verification suite on {device} ...")
    test_online_episodic_prior(device)
    test_gated_delta_rule(device)
    test_v5_models_end_to_end(device)
    print("\nALL V5-HIPPOCAMPUS TESTS PASSED!")


if __name__ == "__main__":
    main()
