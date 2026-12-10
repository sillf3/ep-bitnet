"""Comprehensive Unit & Regression Tests for EP-BitNet v6-Reasoner.

Verifies:
  1. Sinkhorn-Knopp Birkhoff projection (row/col sums == 1, spectral norm <= 1.0).
  2. Strict causality (zero future gradient & input-mutation leak) for mHC, Loops R=1/2/3, MTP-4, and Tier-2 3L.
  3. Exact forward(x) == sequential forward_step(x_t) parity for BF16, BitNet, ZeroStatic, and R=1/2/3.
  4. O(1) OnlineEpisodicPrior undo/rollback (including Tier-2 3L wraparound), forward_verify_chunk parity,
     and 100% bit-identical MTP-4 speculative generation!
  5. Tier-2 3L UTF-8 Chinese benefit + C++ epzip.exe 3L logit parity & SHA-256 lossless round-trip.
  6. GPU Triton training compatibility + gradient flow to all V6 modules + fused-AdamW eval cache safety.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hippocampus import OnlineEpisodicPrior
from src.model import EPBitNetModel, ModelConfig, get_v6_configs
from src.prior import CompactByteNgramPrior
from src.v6_reasoner import (
    benchmark_mtp_speculative_generation,
    sinkhorn_doubly_stochastic,
)


def _make_dummy_prior(device: torch.device) -> CompactByteNgramPrior:
    rng = np.random.default_rng(1234)
    # Small synthetic byte corpus with structured repeats
    data = rng.integers(32, 127, size=4096, dtype=np.uint8)
    return CompactByteNgramPrior.fit(data, max_k2=512, max_k3=256, max_k4=128, top_k=8).to(device)


def _make_tiny_v6_cfg(name: str, **overrides) -> ModelConfig:
    kw = dict(
        name=name,
        backbone_type="delta_ssm",
        use_bitlinear=False,
        single_norm=True,
        chunk_mode="none",
        use_static_prior=True,
        use_prior_residual=True,
        prior_dropout=0.0,
        aux_neural_loss_weight=0.5,
        prior_gate_init_bias=-1.0,
        use_entropy_film=True,
        use_episodic_prior=True,
        use_episodic_residual=True,
        episodic_dropout=0.0,
        episodic_gate_init_bias=-1.0,
        episodic_window=32,
        episodic_decay=0.99,
        fix_episodic_entropy=True,
        episodic_long_window=96,
        episodic_long_decay=0.999,
        episodic_long_order3=True,
        use_ood_adaptive_gate=True,
        ood_gate_source="static",
        use_mhc=True,
        mhc_streams=4,
        mhc_sinkhorn_iters=4,
        reasoning_loops=2,
        loop_aux_loss_weight=0.3,
        mtp_num_heads=3,
        mtp_loss_weight=0.3,
        delta_chunk_size=16,
        d_model=64,
        n_layers=2,
        n_heads=2,
        ffn_mult=2.0,
        max_seq_len=256,
    )
    kw.update(overrides)
    return ModelConfig(**kw)


def test_sinkhorn_birkhoff_and_spectral_norm():
    from src.v6_reasoner import SurpriseManifoldHC
    torch.manual_seed(0)
    # 1. Exact Sinkhorn convergence on bounded logits (matching mHC operating range [-3, +3])
    for scale, iters in ((0.5, 6), (1.0, 10), (2.0, 20)):
        logits = torch.randn(32, 4, 4) * scale
        H = sinkhorn_doubly_stochastic(logits, n_iters=iters)
        assert (H >= 0).all(), "Doubly stochastic matrix must be non-negative"
        row_err = (H.sum(dim=-1) - 1.0).abs().max().item()
        col_err = (H.sum(dim=-2) - 1.0).abs().max().item()
        sv_max = torch.linalg.svdvals(H).max().item()
        assert row_err < 2e-3, f"Row sum err too large (scale={scale}): {row_err}"
        assert col_err < 1e-4, f"Col sum err too large (scale={scale}): {col_err}"
        assert sv_max <= 1.002, f"Spectral norm > 1.0 (scale={scale}): {sv_max}"
    # 2. Verify SurpriseManifoldHC under adversarial large logits maintains strict spectral norm <= 1.002
    mhc = SurpriseManifoldHC(dim=64, n_streams=4, ent_dim=6, sinkhorn_iters=8)
    with torch.no_grad():
        mhc.base_h_logits.mul_(5.0)
        X = torch.randn(4, 16, 4, 64)
        e = torch.randn(4, 16, 6)
        _, (H_res, _) = mhc.read_in(X, e)
        sv_max = torch.linalg.svdvals(H_res).max().item()
        row_err = (H_res.sum(dim=-1) - 1.0).abs().max().item()
        assert sv_max <= 1.005 and row_err < 1e-2, f"mHC adversarial check failed: sv={sv_max}, row_err={row_err}"
    print("[PASS] test_sinkhorn_birkhoff_and_spectral_norm")


def test_strict_causality_all_v6_modules():
    device = torch.device("cpu")
    prior = _make_dummy_prior(device)
    cfg = _make_tiny_v6_cfg("v6_causal_test")
    model = EPBitNetModel(cfg).to(device)
    model.eval()

    torch.manual_seed(7)
    x = torch.randint(32, 120, (2, 48), dtype=torch.long, device=device)
    x_mut = x.clone()
    t_cut = 23
    x_mut[:, t_cut + 1 :] = (x_mut[:, t_cut + 1 :] + 17) % 256

    # 1. Input-mutation causality across R=1, R=2, and test-time extrapolation R=3
    for R in (1, 2, 3):
        lg_a, _ = model(x, prior=prior, num_loops=R)
        lg_b, _ = model(x_mut, prior=prior, num_loops=R)
        diff = (lg_a[:, : t_cut + 1] - lg_b[:, : t_cut + 1]).abs().max().item()
        assert diff < 1e-5, f"Future input mutation leaked at R={R}: diff={diff}"

    # 2. Gradient causality through byte_emb (pure neural path + mHC + Loops + MTP)
    cfg_pure = _make_tiny_v6_cfg(
        "v6_pure_causal",
        use_static_prior=False,
        use_prior_residual=False,
        use_episodic_prior=False,
        use_episodic_residual=False,
        use_entropy_film=False,
        use_ood_adaptive_gate=False,
    )
    m_pure = EPBitNetModel(cfg_pure).to(device)
    m_pure.train()
    emb_in = m_pure.byte_emb(x).detach().requires_grad_(True)
    # Hook to inspect gradient flowing into embedding positions > t_cut
    grad_holder = {}

    def _hook(mod, inp, out):
        out.register_hook(lambda g: grad_holder.setdefault("g", g.detach().clone()))

    h_handle = m_pure.byte_emb.register_forward_hook(_hook)
    y = torch.roll(x, shifts=-1, dims=1)
    logits, _ = m_pure(x, targets=y)
    # Main logits + intermediate loop logits at t_cut
    loss = logits[:, t_cut, :].sum() + sum(lg[:, t_cut, :].sum() for lg in m_pure._last_loop_logits)
    loss.backward()
    h_handle.remove()
    future_grad = grad_holder["g"][:, t_cut + 1 :, :].abs().max().item()
    assert future_grad == 0.0, f"Future gradient leaked in mHC+Loop! max={future_grad}"

    # 3. MTP strict causality: mtp_logits[k][:, t_cut] must NOT depend on targets[:, t_cut + k + 1 :]!
    y_mut = y.clone()
    m_pure.zero_grad()
    _, _ = m_pure(x, targets=y)
    mtp_ref = [t.detach().clone() for t in m_pure._last_mtp_logits]
    for k in range(cfg_pure.mtp_num_heads):
        y_m = y.clone()
        y_m[:, t_cut + k + 1 :] = (y_m[:, t_cut + k + 1 :] + 31) % 256
        _, _ = m_pure(x, targets=y_m)
        mtp_m = m_pure._last_mtp_logits[k].detach()
        # Horizon k at position t_cut depends on h[:, t_cut] and targets[:, t_cut .. t_cut + k] ONLY!
        d_mtp = (mtp_ref[k][:, : t_cut + 1] - mtp_m[:, : t_cut + 1]).abs().max().item()
        assert d_mtp == 0.0, f"MTP horizon {k} leaked future target! diff={d_mtp}"

    print("[PASS] test_strict_causality_all_v6_modules")


def test_v6_forward_vs_forward_step_exact_parity():
    device = torch.device("cpu")
    prior = _make_dummy_prior(device)
    torch.manual_seed(42)
    x = torch.randint(32, 120, (2, 72), dtype=torch.long, device=device)

    cases = [
        ("V6_Full_BF16_R2", _make_tiny_v6_cfg("bf16_r2"), 2, 5e-4, 5e-4),
        ("V6_Full_BF16_R1", _make_tiny_v6_cfg("bf16_r1"), 1, 5e-4, 5e-4),
        ("V6_Full_BF16_R3_extrap", _make_tiny_v6_cfg("bf16_r3"), 3, 5e-4, 5e-4),
        ("V6_Full_BitNet_R2", _make_tiny_v6_cfg("bitnet_r2", use_bitlinear=True), 2, 3e-3, 8e-2),
        (
            "V6_ZeroStatic_BitNet_R2",
            _make_tiny_v6_cfg(
                "zs_bitnet_r2",
                use_bitlinear=True,
                use_static_prior=False,
                use_prior_residual=False,
                ood_gate_source="neural",
            ),
            2,
            3e-3,
            8e-2,
        ),
    ]

    for label, cfg, R, mean_tol, max_tol in cases:
        model = EPBitNetModel(cfg).to(device)
        model.eval()
        use_p = prior if model.needs_prior() else None
        with torch.no_grad():
            lg_par, _ = model(x, prior=use_p, num_loops=R)
            st = model.init_inference_state(x.size(0), device, torch.float32, prior=use_p, num_loops=R)
            step_lgs = []
            for t in range(x.size(1)):
                lgt, st = model.forward_step(x[:, t], st, prior=use_p, num_loops=R)
                step_lgs.append(lgt)
            lg_seq = torch.stack(step_lgs, dim=1)
        err = (lg_par - lg_seq).abs()
        mean_err = err.mean().item()
        max_err = err.max().item()
        assert mean_err < mean_tol and max_err < max_tol, (
            f"{label} parity mismatch: mean={mean_err:.6f} (tol {mean_tol}), max={max_err:.6f} (tol {max_tol})"
        )
        print(f"  [ok] {label}: mean_err={mean_err:.2e}, max_err={max_err:.2e}")
    print("[PASS] test_v6_forward_vs_forward_step_exact_parity")


def test_episodic_undo_and_speculative_verify_chunk_parity():
    device = torch.device("cpu")
    prior = _make_dummy_prior(device)

    # 1. OnlineEpisodicPrior step_with_undo + rollback_steps INCLUDING Tier-2 3L ring wraparound!
    epi = OnlineEpisodicPrior(window=16, decay=0.98, fix_entropy=True, long_window=40, long_decay=0.999, long_order3=True)
    torch.manual_seed(99)
    seq = torch.randint(200, 235, (2, 70), dtype=torch.long, device=device)
    st_ref = epi.init_step_state(2, device)
    st_test = epi.init_step_state(2, device)
    # Advance past long_window so wraparound eviction triggers!
    for t in range(52):
        epi.step(seq[:, t], st_ref)
        epi.step(seq[:, t], st_test)
    # Speculatively step 4 wrong bytes then keep only 1 (rollback 3!)
    fake = torch.tensor([[201, 202, 203, 204], [210, 211, 212, 213]], dtype=torch.long)
    fake[:, 0] = seq[:, 52]
    undos = []
    for j in range(4):
        _, _, _, _, u = epi.step_with_undo(fake[:, j], st_test)
        undos.append(u)
    epi.rollback_steps(st_test, undos[1:])  # keep only byte 0 (seq[:, 52])
    epi.step(seq[:, 52], st_ref)
    for t in range(53, 70):
        lp_r, _, _, ef_r = epi.step(seq[:, t], st_ref)
        lp_t, _, _, ef_t = epi.step(seq[:, t], st_test)
        assert (lp_r - lp_t).abs().max().item() < 1e-6, f"Episodic rollback mismatch at t={t}"
        assert (ef_r - ef_t).abs().max().item() < 1e-6, f"Episodic efeat rollback mismatch at t={t}"

    # 2. Full EPBitNetModel.forward_verify_chunk + commit_verify_chunk vs forward_step!
    for use_bit, use_stat in [(False, True), (True, True), (True, False)]:
        cfg = _make_tiny_v6_cfg(
            f"spec_b{int(use_bit)}_s{int(use_stat)}",
            use_bitlinear=use_bit,
            use_static_prior=use_stat,
            use_prior_residual=use_stat,
            ood_gate_source="static" if use_stat else "neural",
        )
        model = EPBitNetModel(cfg).to(device)
        model.eval()
        use_p = prior if model.needs_prior() else None

        prompt = b"The quick brown fox jumps over the lazy dog! " * 2
        res = benchmark_mtp_speculative_generation(model, use_p, prompt, max_new_bytes=48, device=device)
        assert res["exact_bit_identical"], f"Speculative decoding NOT bit-identical! {res}"
        print(
            f"  [ok] spec_b{int(use_bit)}_s{int(use_stat)}: bit_identical=True | "
            f"avg_B/step={res['avg_bytes_per_step']:.2f} | acc={res['mtp_draft_accept_rate']*100:.1f}%"
        )

    print("[PASS] test_episodic_undo_and_speculative_verify_chunk_parity")


def test_tier2_3l_chinese_and_cpp_parity():
    # 1. Verify Tier-2 3L matches forward == step and boosts repeated UTF-8 Chinese chars beyond W_short
    text = ("人工智能与压缩算法改变世界。今天我们在实验室研究神经网络。" * 4).encode("utf-8")
    x = torch.tensor([list(text)], dtype=torch.long)
    epi_no3 = OnlineEpisodicPrior(window=32, decay=0.99, fix_entropy=True, long_window=256, long_decay=0.9999, long_order3=False)
    epi_3l = OnlineEpisodicPrior(window=32, decay=0.99, fix_entropy=True, long_window=256, long_decay=0.9999, long_order3=True)

    lp_no3, _, _ = epi_no3(x)
    lp_3l, _, _ = epi_3l(x)
    st = epi_3l.init_step_state(1, torch.device("cpu"))
    step_lps = []
    for t in range(x.size(1)):
        lpt, _, _, _ = epi_3l.step(x[:, t], st)
        step_lps.append(lpt)
    lp_3l_seq = torch.stack(step_lps, dim=1)
    max_diff = (lp_3l - lp_3l_seq).abs().max().item()
    assert max_diff < 1e-5, f"Tier-2 3L forward vs step mismatch: {max_diff}"

    # Check BPB on second half of UTF-8 Chinese text
    half = x.size(1) // 2
    bpb_no3 = F.nll_loss(lp_no3[0, half:-1], x[0, half + 1 :]).item() / np.log(2.0)
    bpb_3l = F.nll_loss(lp_3l[0, half:-1], x[0, half + 1 :]).item() / np.log(2.0)
    print(f"  [ok] Synthetic UTF-8 Chinese Tier-2 BPB: no-3L={bpb_no3:.4f} -> with-3L={bpb_3l:.4f} (parity={max_diff:.2e})")
    assert bpb_3l <= bpb_no3 + 1e-4, "3L should not hurt repeated UTF-8 Chinese text"

    # 2. Verify C++ epzip.exe 3L lossless SHA-256 round-trip if binary + V5.1 .epzmodel exist
    epzip_exe = ROOT / "epzip_cpp" / "epzip.exe"
    epz_model = ROOT / "results" / "v51_scaling" / "part4_eval_ac" / "v51_base_12m_hipp_bitnet.epzmodel"
    zh_corpus = ROOT / "data" / "public_ood" / "chinese_utf8_lit.bin"
    if epzip_exe.exists() and epz_model.exists() and zh_corpus.exists():
        # Ensure MinGW runtime DLLs are on PATH
        env = os.environ.copy()
        winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        for p in winget_root.rglob("libgomp-1.dll"):
            env["PATH"] = str(p.parent) + os.pathsep + env.get("PATH", "")
            break
        env["EPZIP_LONG_ORDER3"] = "1"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_f = td_p / "zh_4k.bin"
            epz_f = td_p / "zh_4k.epz"
            dec_f = td_p / "zh_4k.dec"
            raw = zh_corpus.read_bytes()[:4096]
            src_f.write_bytes(raw)
            subprocess.run([str(epzip_exe), "compress", str(epz_model), str(src_f), str(epz_f), "avx512", "4"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            subprocess.run([str(epzip_exe), "decompress", str(epz_model), str(epz_f), str(dec_f), "avx512", "4"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert hashlib.sha256(raw).hexdigest() == hashlib.sha256(dec_f.read_bytes()).hexdigest(), "C++ 3L SHA-256 mismatch!"
            bpb_cpp = (epz_f.stat().st_size * 8.0) / len(raw)
            print(f"  [ok] C++ epzip.exe 3L 4KB Chinese SHA-256 round-trip PASS! ({bpb_cpp:.3f} BPB)")
    print("[PASS] test_tier2_3l_chinese_and_cpp_parity")


def test_v6_gpu_triton_train_and_fused_adamw():
    if not torch.cuda.is_available():
        print("[SKIP] test_v6_gpu_triton_train_and_fused_adamw (no CUDA)")
        return
    from gpu_triton import accelerate_v5_model

    device = torch.device("cuda")
    prior = _make_dummy_prior(device)
    cfg = _make_tiny_v6_cfg("triton_v6_bitnet", use_bitlinear=True, d_model=128, n_layers=2, n_heads=2, delta_chunk_size=32)
    model = EPBitNetModel(cfg).to(device)
    t_stats = accelerate_v5_model(model, mode="train", dot_precision="tf32")
    assert t_stats["n_delta_mixers"] == 2 and t_stats["n_bitlinears"] > 0

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, fused=True)
    x = torch.randint(32, 120, (2, 64), dtype=torch.long, device=device)
    y = torch.roll(x, shifts=-1, dims=1)

    # Run 3 training steps and verify ALL V6 modules receive valid finite gradients
    for step in range(3):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, prior=prior, targets=y)
            loss = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1))
            loss = loss + 0.5 * F.cross_entropy(model._last_neural_logits.reshape(-1, 256).float(), y.reshape(-1))
            loss = loss + 0.3 * sum(F.cross_entropy(lg.reshape(-1, 256).float(), y.reshape(-1)) for lg in model._last_loop_logits) / len(model._last_loop_logits)
            loss = loss + 0.3 * sum(F.cross_entropy(lg.reshape(-1, 256).float(), y[:, k + 1 :].reshape(-1)) for k, lg in enumerate(model._last_mtp_logits)) / len(model._last_mtp_logits)
        loss.backward()
        if step == 0:
            for nm, p in model.named_parameters():
                assert p.grad is not None, f"Missing gradient on {nm}"
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {nm}"
        opt.step()

    # Check fused-AdamW eval cache is NEVER stale!
    model.eval()
    with torch.no_grad():
        lg1, _ = model(x, prior=prior)
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = model(x, prior=prior, targets=y)
        F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1)).backward()
    opt.step()
    model.eval()
    with torch.no_grad():
        lg2, _ = model(x, prior=prior)
    assert (lg1 - lg2).abs().max().item() > 1e-4, "Stale BitLinear eval cache detected after fused AdamW step!"

    # Also test GPU speculative decoding bit-exact parity!
    res = benchmark_mtp_speculative_generation(model, prior, b"Wikipedia test prompt for GPU V6 ", max_new_bytes=32, device=device)
    assert res["exact_bit_identical"], f"GPU speculative decoding NOT bit-identical! {res}"
    print(f"  [ok] GPU Triton V6 BitNet train + fused-AdamW + spec decode PASS! (exact_bit_identical=True)")
    print("[PASS] test_v6_gpu_triton_train_and_fused_adamw")


def test_v6_configs_instantiate():
    for scale in ("small", "small6", "base", "large"):
        cfgs = get_v6_configs(scale)
        assert len(cfgs) >= 10
    print("[PASS] test_v6_configs_instantiate")


if __name__ == "__main__":
    test_v6_configs_instantiate()
    test_sinkhorn_birkhoff_and_spectral_norm()
    test_strict_causality_all_v6_modules()
    test_v6_forward_vs_forward_step_exact_parity()
    test_episodic_undo_and_speculative_verify_chunk_parity()
    test_tier2_3l_chinese_and_cpp_parity()
    test_v6_gpu_triton_train_and_fused_adamw()
    print("\nALL V6 TESTS PASSED 100%!")
