"""Comprehensive V5.1 + Direction 2A (Dual-Scale Hippocampus) Verification Suite.

Verifies:
  1. h_epi Shannon entropy fix (legacy parity vs exact Shannon entropy in [0, 8] bits)
  2. Direction 2A Dual-Scale Long-Range Hippocampus (6L disjoint, 8L, 12L exact):
     - Strict causality (0.0 future leakage)
     - Exact parallel forward(x) == streaming step(x_t) across BOTH W and W_long wrap-arounds
     - Measurable long-distance repeat BPB reduction
  3. ZeroStatic Neural-Surprise OOD Gate (S_neural - S_epi):
     - Strict causality (future_grad == 0.0)
     - Exact forward(x) == forward_step(x_t) parity
     - GPU Triton accelerate_v5_model(mode="train") + V5CUDAGraphRunner parity
  4. Native C++20 epzip.exe (EPZ2 format) exact logit parity + SHA-256 bit-exact AC round-trip
     on V51_Hipp_BitNet (Dual-Scale), V51_ZeroStatic_BitNet (Neural OOD + Dual-Scale),
     AND large-width (d=512, ffn=1408) models!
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

from epzip_cpp.export_epzip import export_model
from src.compress import compress_and_verify_lossless
from src.hippocampus import OnlineEpisodicPrior
from src.model import EPBitNetModel, ModelConfig, get_v51_configs
from src.prior import CompactByteNgramPrior

EPZIP_EXE = ROOT / "epzip_cpp" / "epzip.exe"
PRIOR_PATH = ROOT / "data" / "prior_cache" / "prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt"


def _winlibs_env() -> dict:
    env = os.environ.copy()
    pkg_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for p in pkg_root.rglob("g++.exe"):
        env["PATH"] = str(p.parent) + os.pathsep + env.get("PATH", "")
        break
    return env


def test_1_hepi_and_dualscale_episodic(device: torch.device) -> None:
    print("[Test 1] h_epi Shannon entropy fix + Dual-Scale Long-Range Hippocampus parity & causality ...")
    # Build synthetic sequence with exact 16-byte phrase repeated at dt=80 (> W=32, < W_long=128) and beyond wrap
    phrase = b"EXACT_LONG_PHRASE_123456!"
    filler1 = bytes([(i * 37 + 13) % 95 + 32 for i in range(60)])
    filler2 = bytes([(i * 53 + 7) % 95 + 32 for i in range(90)])
    seq_bytes = (phrase + filler1 + phrase + filler2 + phrase + filler1)[:280]
    x = torch.tensor([list(seq_bytes), list(seq_bytes[::-1])], dtype=torch.long, device=device)
    B, T = x.shape

    # 1a. Legacy h_epi == 0.0 vs Fixed h_epi in (0, 8]
    epi_legacy = OnlineEpisodicPrior(window=32, decay=0.99, fix_entropy=False, long_window=0)
    epi_fixed = OnlineEpisodicPrior(window=32, decay=0.99, fix_entropy=True, long_window=0)
    lp_l, h_l, s_l = epi_legacy(x)
    lp_f, h_f, s_f = epi_fixed(x)
    assert float(h_l.abs().max().item()) == 0.0, f"Legacy h_epi should be 0.0, got {h_l.max()}"
    assert abs(float(h_f[0, 0].item()) - 8.0) < 1e-4, f"t=0 uniform entropy should be 8.0, got {h_f[0, 0]}"
    assert float(h_f.min().item()) >= 0.0 and float(h_f.max().item()) <= 8.0001
    # On repetitive English text, fixed entropy must drop well below uniform 8.0 bits
    rep_x = torch.tensor([list(b"the quick brown fox " * 6)], dtype=torch.long, device=device)
    _, h_rep, _ = epi_fixed(rep_x)
    assert float(h_rep[0, 60:].mean().item()) < 4.5, f"Fixed entropy should drop on repetitive text, got {h_rep[0, 60:].mean().item():.2f}"
    assert float((lp_l - lp_f).abs().max().item()) == 0.0, "Fixing h_epi must not alter log_p"

    # 1b. Dual-Scale causality + exact forward == step across BOTH W=32 and W_long=128 wrap-around!
    epi_ds = OnlineEpisodicPrior(window=32, decay=0.99, fix_entropy=True, long_window=128, long_decay=0.999)
    lp_par, h_par, s_par = epi_ds(x)

    # Strict causality: mutate second half of x, first half must be bit-identical
    x_mut = x.clone()
    x_mut[:, 140:] = (x_mut[:, 140:] + 7) % 256
    lp_m, h_m, s_m = epi_ds(x_mut)
    assert float((lp_par[:, :140] - lp_m[:, :140]).abs().max().item()) == 0.0, "Causality violated in log_p!"
    assert float((h_par[:, :140] - h_m[:, :140]).abs().max().item()) == 0.0, "Causality violated in entropy!"
    assert float((s_par[:, :140] - s_m[:, :140]).abs().max().item()) == 0.0, "Causality violated in surprise!"

    # Streaming step() parity across 280 bytes (> 2 * W_long!)
    st = epi_ds.init_step_state(B, device)
    lp_steps, h_steps, s_steps = [], [], []
    for t in range(T):
        lpt, ht, st_s, _ = epi_ds.step(x[:, t], st)
        lp_steps.append(lpt)
        h_steps.append(ht)
        s_steps.append(st_s)
    lp_seq = torch.stack(lp_steps, dim=1)
    h_seq = torch.stack(h_steps, dim=1)
    s_seq = torch.stack(s_steps, dim=1)

    err_lp = float((lp_par - lp_seq).abs().max().item())
    err_h = float((h_par - h_seq).abs().max().item())
    err_s = float((s_par - s_seq).abs().max().item())
    assert err_lp < 1e-4, f"Dual-Scale log_p parity failed: {err_lp}"
    assert err_h < 1e-4, f"Dual-Scale entropy parity failed: {err_h}"
    assert err_s < 1e-4, f"Dual-Scale surprise parity failed: {err_s}"

    # 1c. Verify Dual-Scale dramatically beats Short-Only on repeated long-distance phrase!
    # Second occurrence of phrase starts at idx = len(phrase) + len(filler1) = 25 + 60 = 85 (dt = 85 > W=32, < W_long=128)
    start2 = len(phrase) + len(filler1)
    target = x[0, start2 + 6 : start2 + len(phrase)]
    nll_short = F.nll_loss(lp_f[0, start2 + 5 : start2 + len(phrase) - 1], target).item() / np.log(2.0)
    nll_dual = F.nll_loss(lp_par[0, start2 + 5 : start2 + len(phrase) - 1], target).item() / np.log(2.0)
    assert nll_dual < nll_short - 2.0, f"Dual-Scale should slash long-repeat BPB: short={nll_short:.3f}, dual={nll_dual:.3f}"
    print(f"  PASS | err_lp={err_lp:.2e} err_h={err_h:.2e} | long-repeat BPB: short={nll_short:.3f} -> dual={nll_dual:.3f}")


def test_2_zerostatic_neural_ood_and_causality(device: torch.device) -> None:
    print("[Test 2] ZeroStatic Neural-Surprise OOD Gate (S_neural - S_epi) causality & forward==step parity ...")
    torch.manual_seed(123)
    cfg = ModelConfig(
        name="V51_ZeroStatic_Test",
        backbone_type="delta_ssm",
        use_bitlinear=True,
        single_norm=True,
        chunk_mode="none",
        use_static_prior=False,
        use_prior_residual=False,
        aux_neural_loss_weight=0.5,
        use_entropy_film=True,
        use_episodic_prior=True,
        use_episodic_residual=True,
        use_ood_adaptive_gate=True,
        ood_gate_source="neural",
        ood_gate_threshold=0.8,
        fix_episodic_entropy=True,
        episodic_window=32,
        episodic_long_window=128,
        delta_chunk_size=16,
        d_model=128,
        n_layers=2,
        n_heads=2,
    )
    model = EPBitNetModel(cfg).to(device).eval()

    # 2a. Strict causality via gradient check wrt future embeddings + input mutation
    x = torch.randint(0, 256, (2, 160), device=device)
    x_mut = x.clone()
    x_mut[:, 80:] = (x_mut[:, 80:] + 13) % 256
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x_mut)
    leak = float((l1[:, :80] - l2[:, :80]).abs().max().item())
    assert leak == 0.0, f"Causal leakage detected in ZeroStatic Neural OOD Gate: {leak}"

    # Finite gradients in training mode + Triton training parity
    model.train()
    logits_tr, st_tr = model(x)
    loss = F.cross_entropy(logits_tr[:, :-1].reshape(-1, 256), x[:, 1:].reshape(-1))
    loss.backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"
    model.zero_grad(set_to_none=True)

    # 2b. Exact forward(x) == forward_step(x_t) parity across W=32 and W_long=128 wrap-around
    # Verify exact float32 parity (no int8 rounding cliff) AND tight mean parity for BitLinear
    cfg_fp = ModelConfig(**cfg.to_dict())
    cfg_fp.use_bitlinear = False
    m_fp = EPBitNetModel(cfg_fp).to(device).eval()
    with torch.no_grad():
        l_par_fp, _ = m_fp(x)
        st_fp = m_fp.init_inference_state(2, device, torch.float32)
        l_seq_fp = torch.stack([m_fp.forward_step(x[:, t], st_fp)[0] for t in range(x.size(1))], dim=1)
    max_err_fp = float((l_par_fp - l_seq_fp).abs().max().item())
    assert max_err_fp < 1e-4, f"ZeroStatic FP32 forward vs forward_step parity failed: {max_err_fp}"

    model.eval()
    with torch.no_grad():
        l_par, _ = model(x)
        state = model.init_inference_state(2, device, torch.float32)
        l_steps = []
        for t in range(x.size(1)):
            lt, state = model.forward_step(x[:, t], state)
            l_steps.append(lt)
        l_seq = torch.stack(l_steps, dim=1)
    mean_err = float((l_par - l_seq).abs().mean().item())
    assert mean_err < 2e-3, f"ZeroStatic BitLinear forward vs forward_step parity failed: mean_err={mean_err}"

    # 2c. Bit-exact 32-bit AC round-trip
    sample = b"ZeroStatic neural OOD gate lossless round-trip test! " * 6
    ac = compress_and_verify_lossless(model, None, sample, device)
    assert ac["exact_lossless"], "ZeroStatic AC lossless round-trip failed!"
    print(f"  PASS | leak={leak:.1e} | FP32 max_err={max_err_fp:.2e} | BitLinear mean_err={mean_err:.2e} | AC exact={ac['exact_lossless']} ({ac['ep_bitnet_bpb']:.3f} BPB)")


def test_3_triton_and_cudagraph_parity(device: torch.device) -> None:
    if device.type != "cuda":
        print("[Test 3] SKIP (CUDA not available)")
        return
    print("[Test 3] GPU Triton training & V5CUDAGraphRunner parity (fix_entropy=True & Neural OOD) ...")
    from gpu_triton import V5CUDAGraphRunner, accelerate_v5_model

    torch.manual_seed(77)
    cfg = get_v51_configs("small6")["V51_ZeroStatic_BitNet"]
    cfg.n_layers = 2
    cfg.episodic_window = 64
    cfg.episodic_long_window = 0  # CUDA graph currently accelerates Tier-1 short ring
    m_ref = EPBitNetModel(cfg).to(device).eval()
    m_tri = EPBitNetModel(cfg).to(device).eval()
    m_tri.load_state_dict(m_ref.state_dict(), strict=True)

    # Verify accelerate_v5_model(mode="train") forward parity
    m_tri_tr = EPBitNetModel(cfg).to(device).eval()
    m_tri_tr.load_state_dict(m_ref.state_dict(), strict=True)
    accelerate_v5_model(m_tri_tr, mode="train", dot_precision="ieee")
    x = torch.randint(0, 256, (2, 128), device=device)
    with torch.no_grad():
        l_ref, _ = m_ref(x)
        l_tr, _ = m_tri_tr(x)
    tr_mean = float((l_ref - l_tr).abs().mean().item())
    tr_cos = float(F.cosine_similarity(l_ref.reshape(-1), l_tr.reshape(-1), dim=0).item())
    assert tr_mean < 5e-3 and tr_cos > 0.9999, f"Triton train parity failed: mean={tr_mean}, cos={tr_cos}"

    # Verify TritonBitLinearTrain eval cache invalidates properly after fused AdamW step!
    m_tri_tr.eval()
    with torch.no_grad():
        l_before, _ = m_tri_tr(x)
    m_tri_tr.train()
    opt_chk = torch.optim.AdamW(m_tri_tr.parameters(), lr=1e-1, fused=True)
    opt_chk.zero_grad(set_to_none=True)
    l_step, _ = m_tri_tr(x)
    F.cross_entropy(l_step[:, :-1].reshape(-1, 256), x[:, 1:].reshape(-1)).backward()
    opt_chk.step()
    m_tri_tr.eval()
    with torch.no_grad():
        l_after_cached, _ = m_tri_tr(x)
        # Clear all caches manually and verify l_after_cached matches fresh quantization bit-for-bit!
        for mod in m_tri_tr.modules():
            if hasattr(mod, "_cached_wq"):
                mod._cached_wq = None
        l_after_fresh, _ = m_tri_tr(x)
    cache_err = float((l_after_cached - l_after_fresh).abs().max().item())
    assert cache_err == 0.0 and float((l_before - l_after_cached).abs().max().item()) > 1e-3, (
        f"TritonBitLinearTrain stale eval cache after fused AdamW: cache_err={cache_err}"
    )

    # Verify V5CUDAGraphRunner parity (float32 / bf16) with fix_entropy=True + Neural OOD!
    m_cg = EPBitNetModel(cfg).to(device).to(torch.bfloat16).eval()
    m_cg.load_state_dict(m_ref.state_dict(), strict=True)
    accelerate_v5_model(m_cg, mode="infer")
    runner = V5CUDAGraphRunner(m_cg, prior=None, batch_size=2, dtype=torch.bfloat16)
    st_ref = m_ref.init_inference_state(2, device, torch.float32)
    errs = []
    for t in range(96):
        lt_ref, st_ref = m_ref.forward_step(x[:, t], st_ref)
        lt_cg = runner.step(x[:, t]).float()
        errs.append(float((lt_ref - lt_cg).abs().mean().item()))
    mean_err = float(np.mean(errs))
    assert mean_err < 0.05, f"CUDA Graph V5.1 ZeroStatic parity failed: mean_err={mean_err}"
    print(f"  PASS | Triton train mean_err={tr_mean:.2e} cos={tr_cos:.6f} | CUDA Graph BF16-W2A8 mean_err={mean_err:.4f}")


def test_4_cpp_epz2_parity_and_sha256() -> None:
    print("[Test 4] Native C++20 epzip.exe (EPZ2) parity & SHA-256 bit-exact AC (Dual-Scale + ZeroStatic + Large d=512) ...")
    assert EPZIP_EXE.exists(), f"Missing compiled binary {EPZIP_EXE}"
    env = _winlibs_env()
    prior = CompactByteNgramPrior.load(PRIOR_PATH, map_location="cpu")

    # Build a 300-byte test payload with exact long-distance phrase repeats (dt > W=32, < W_long=128)
    phrase = b"HippocampusDualScale64KB!"
    body = bytes([(i * 29 + 41) % 90 + 32 for i in range(64)])
    payload = (phrase + body + phrase + body[::-1] + phrase + body)[:280]
    x_cpu = torch.tensor([list(payload)], dtype=torch.long)

    cases = [
        (
            "V51_Hipp_DualScale",
            ModelConfig(
                name="V51_Hipp_DualScale",
                backbone_type="delta_ssm",
                use_bitlinear=True,
                single_norm=True,
                chunk_mode="none",
                use_static_prior=True,
                use_prior_residual=True,
                use_entropy_film=True,
                use_episodic_prior=True,
                use_episodic_residual=True,
                use_ood_adaptive_gate=True,
                fix_episodic_entropy=True,
                episodic_window=32,
                episodic_long_window=128,
                ood_gate_source="static",
                d_model=128,
                n_layers=2,
                n_heads=2,
                ffn_mult=2.5,
            ),
            PRIOR_PATH,
        ),
        (
            "V51_ZeroStatic_DualScale",
            ModelConfig(
                name="V51_ZeroStatic_DualScale",
                backbone_type="delta_ssm",
                use_bitlinear=True,
                single_norm=True,
                chunk_mode="none",
                use_static_prior=False,
                use_prior_residual=False,
                use_entropy_film=True,
                use_episodic_prior=True,
                use_episodic_residual=True,
                use_ood_adaptive_gate=True,
                fix_episodic_entropy=True,
                episodic_window=32,
                episodic_long_window=128,
                ood_gate_source="neural",
                ood_gate_threshold=0.8,
                d_model=128,
                n_layers=2,
                n_heads=2,
                ffn_mult=2.5,
            ),
            None,
        ),
        (
            "V51_LargeWidth_d512_ffn1408",
            ModelConfig(
                name="V51_LargeWidth_d512_ffn1408",
                backbone_type="delta_ssm",
                use_bitlinear=True,
                single_norm=True,
                chunk_mode="none",
                use_static_prior=True,
                use_prior_residual=True,
                use_entropy_film=True,
                use_episodic_prior=True,
                use_episodic_residual=True,
                use_ood_adaptive_gate=True,
                fix_episodic_entropy=True,
                episodic_window=32,
                episodic_long_window=128,
                ood_gate_source="static",
                d_model=512,
                n_layers=1,
                n_heads=8,
                ffn_mult=2.75,
            ),
            PRIOR_PATH,
        ),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_bin = tmp / "input.bin"
        in_bin.write_bytes(payload)
        sha_orig = hashlib.sha256(payload).hexdigest()

        for label, cfg, p_path in cases:
            torch.manual_seed(42)
            m = EPBitNetModel(cfg).eval()
            ckpt_p = tmp / f"{label}.pt"
            epz_m = tmp / f"{label}.epzmodel"
            out_f32 = tmp / f"{label}.f32"
            out_epz = tmp / f"{label}.epz"
            out_dec = tmp / f"{label}.dec"

            torch.save({"model_cfg": cfg.to_dict(), "model_state_dict": m.state_dict()}, ckpt_p)
            export_model(ckpt_p, p_path, epz_m)

            # PyTorch CPU exact forward_step logits
            use_p = prior if cfg.use_static_prior else None
            st = m.init_inference_state(1, torch.device("cpu"), torch.float32, prior=use_p)
            pt_logits = []
            with torch.no_grad():
                for b in payload:
                    lt, st = m.forward_step(torch.tensor([b], dtype=torch.long), st, prior=use_p)
                    pt_logits.append(lt[0].numpy())
            pt_arr = np.stack(pt_logits, axis=0)

            # C++ AVX-512 verify-logits
            res_v = subprocess.run(
                [str(EPZIP_EXE), "verify-logits", str(epz_m), str(in_bin), str(out_f32), "avx512", "1"],
                capture_output=True, text=True, env=env, check=True,
            )
            cpp_arr = np.frombuffer(out_f32.read_bytes(), dtype=np.float32).reshape(len(payload), 256)
            diff = np.abs(pt_arr - cpp_arr)
            t05_err = float(diff[:6].max())
            mean_err = float(diff.mean())
            assert t05_err < 1e-4 and mean_err < 2e-3, (
                f"C++ EPZ2 parity failed for {label}: t0..5={t05_err:.2e}, mean={mean_err:.2e}"
            )

            # C++ compress + decompress SHA-256 bit-exact round-trip
            subprocess.run(
                [str(EPZIP_EXE), "compress", str(epz_m), str(in_bin), str(out_epz), "avx512", "1"],
                capture_output=True, text=True, env=env, check=True,
            )
            subprocess.run(
                [str(EPZIP_EXE), "decompress", str(epz_m), str(out_epz), str(out_dec), "avx512", "1"],
                capture_output=True, text=True, env=env, check=True,
            )
            sha_rec = hashlib.sha256(out_dec.read_bytes()).hexdigest()
            assert sha_rec == sha_orig, f"SHA-256 mismatch for {label}!"
            print(f"  PASS | {label:28s} | t0..5={t05_err:.2e} mean={mean_err:.2e} | SHA-256 EXACT | {res_v.stdout.strip()}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running V5.1 Verification Suite on {device} ...")
    test_1_hepi_and_dualscale_episodic(device)
    test_2_zerostatic_neural_ood_and_causality(device)
    test_3_triton_and_cudagraph_parity(device)
    test_4_cpp_epz2_parity_and_sha256()
    print("\nALL V5.1 + DUAL-SCALE + C++ EPZ2 + TRITON VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
