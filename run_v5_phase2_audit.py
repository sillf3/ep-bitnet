"""EP-BitNet v5-Hippocampus Reviewer-Proof Audit Suite (P0-1 through P0-4).

Closes every remaining reviewer critique on top of Phase 2:
  - P0-1 (fair_ood)        : Confound-free dual-track OOD evaluation on 12M base checkpoints:
                               Track A: Strict identical window L=512 across all models
                               Track B: Fair persistent-episodic L=2048 (Transformer resets ONLY 512-byte KV-cache,
                                        preserving full 2048-byte OnlineEpisodicPrior + OOD EMA identically to V5 SSM!)
                               Track C: Exact OODGate=False vs True toggle ablation on 12M BF16 & BitNet
                               Track D: OnlineEpisodicPrior window sweep W in {256, 512, 1024, 2048, 4096}
  - P0-2 (fair_ac)         : 5-Domain x 5 Uniformly-Spaced 1 KB Packets (25 packets total, mean +/- std, 100% bit-exact!)
                             comparing V5 12M BF16, 4.41 MB BitNet, Persistent-Episodic Transformer vs
                             gzip -9, bzip2 -9, lzma -9, cold zstd -19, and 90M-trained 1.4 MB enwik8-dict zstd -19!
  - P0-3 (seeds)           : 3-Seed Statistical Significance (seeds 42, 137, 2026) on 4 decisive small6 models
                             (V5_Hippocampus_OOD_BF16, V5_Abl_NoSurpriseGate, V5_GLA_Episodic, V5_Transformer_Episodic)
  - P0-4 (zerostatic_niah) : (4A) 12M Zero-Offline-Prior 3.00 MB V5_Hippocampus_ZeroStatic_BitNet (0 MB static table!)
                             (4B) Real-Text Wikipedia Needle-in-a-Haystack (enwik8 test bytes as high-entropy
                                  distractors, trained L=256 -> extrapolated 2x/4x/8x up to L=2048!)
"""

from __future__ import annotations

import argparse
import bz2
import json
import lzma
import math
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

from run_v5_phase2_colab import load_rich_ood_corpora
from src.bitlinear import model_size_report
from src.compress import compress_and_verify_lossless, compress_prior_only_lossless
from src.data import load_enwik8_splits
from src.hippocampus import OnlineEpisodicPrior
from src.model import EPBitNetModel, ModelConfig, get_v5_configs
from src.prior import build_or_load_compact_oof_priors
from src.train import TrainConfig, cosine_lr, evaluate_bpb, make_amp_ctx, resolve_amp, set_seed, train_and_evaluate

LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# Confound-Free Persistent-Episodic Forward for Chunked-KV RoPE Transformer
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_chunked_kv_persistent_epi(
    model: EPBitNetModel,
    x: torch.Tensor,
    prior,
    kv_chunk_len: int = 512,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run Transformer blocks in non-overlapping kv_chunk_len blocks (fair RoPE cap) while keeping
    StaticPrior, OnlineEpisodicPrior, and Causal OOD EMA strictly persistent across the ENTIRE sequence x!
    """
    B, T = x.shape
    stats = {"prior_gate_mean": 0.0, "episodic_gate_mean": 0.0, "ood_tau_mean": 0.0}

    log_p_next = log_p_epi = e_stat = e_epi = e_feat = None
    surprise_stat = surprise_epi = None

    if model.has_static_signal:
        log_p_next, entropy_next, surprise_stat = prior(x)
        e_stat = prior.normalized_entropy_features(entropy_next, surprise_stat)
    if model.episodic_prior is not None:
        log_p_epi, epi_ent, surprise_epi = model.episodic_prior(x)
        e_epi = model.episodic_prior.normalized_entropy_features(epi_ent, surprise_epi)

    if e_stat is not None and e_epi is not None:
        novelty_gap = e_stat[..., 0] - e_epi[..., 0]
        e_feat = torch.cat([e_stat, e_epi[..., :2], novelty_gap.unsqueeze(-1)], dim=-1)
    elif e_stat is not None:
        e_feat = e_stat
    elif e_epi is not None:
        e_feat = e_epi

    h = model.byte_emb(x)
    if model.ent_in_proj is not None and e_feat is not None:
        h = h + model.ent_in_proj(e_feat.to(h.dtype))

    # Process ONLY the neural Transformer blocks in fair kv_chunk_len chunks (zero RoPE OOD!)
    h_chunks = []
    for s in range(0, T, kv_chunk_len):
        e = min(s + kv_chunk_len, T)
        hc = h[:, s:e, :]
        ec = e_feat[:, s:e, :] if (e_feat is not None and model.cfg.use_entropy_film) else None
        for blk in model.blocks:
            hc = blk(hc, e_feat=ec)
        h_chunks.append(hc)
    h = torch.cat(h_chunks, dim=1)

    h = model.final_norm(h)
    neural_logits = model.lm_head(h)

    if (
        model.cfg.use_ood_adaptive_gate
        and surprise_stat is not None
        and surprise_epi is not None
        and model.episodic_gate is not None
    ):
        ema_d = model._causal_ema(surprise_stat - surprise_epi, model.cfg.ood_ema_rho)
        ood_tau = torch.sigmoid(model.cfg.ood_gate_slope * (ema_d - model.cfg.ood_gate_threshold)).unsqueeze(-1)
        stats["ood_tau_mean"] = float(ood_tau.mean().item())
        tau_cast = ood_tau.to(neural_logits.dtype)
        base_neural_lp = F.log_softmax(neural_logits.float(), dim=-1).to(neural_logits.dtype)
        logits = (1.0 - model.cfg.ood_neural_damp * tau_cast) * base_neural_lp
        if model.prior_gate is not None and log_p_next is not None and e_feat is not None:
            lam = 1.5 * torch.sigmoid(model.prior_gate(torch.cat([h, e_feat.to(h.dtype)], dim=-1))) * (1.0 - tau_cast)
            logits = logits + lam * log_p_next.to(logits.dtype)
            stats["prior_gate_mean"] = float(lam.mean().item())
        if model.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
            lam_epi = 1.5 * torch.sigmoid(model.episodic_gate(torch.cat([h, e_feat.to(h.dtype)], dim=-1)))
            lam_epi_ood = lam_epi + tau_cast * (1.0 - lam_epi).clamp(min=0.0)
            logits = logits + lam_epi_ood * log_p_epi.to(logits.dtype)
            stats["episodic_gate_mean"] = float(lam_epi_ood.mean().item())
    else:
        logits = neural_logits
        if model.prior_gate is not None and log_p_next is not None and e_feat is not None:
            lam = 1.5 * torch.sigmoid(model.prior_gate(torch.cat([h, e_feat.to(h.dtype)], dim=-1)))
            logits = logits + lam * log_p_next.to(logits.dtype)
            stats["prior_gate_mean"] = float(lam.mean().item())
        if model.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
            lam_epi = 1.5 * torch.sigmoid(model.episodic_gate(torch.cat([h, e_feat.to(h.dtype)], dim=-1)))
            logits = logits + lam_epi * log_p_epi.to(logits.dtype)
            stats["episodic_gate_mean"] = float(lam_epi.mean().item())

    return logits, stats


@torch.no_grad()
def eval_bpb_fair(
    model: EPBitNetModel,
    prior,
    raw_bytes: bytes,
    seq_len: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    chunk_transformer_kv: bool = False,
) -> Dict[str, float]:
    model.eval()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = len(arr)
    eff_len = min(seq_len, n - 1)
    n_seq = (n - 1) // eff_len
    if n_seq == 0:
        return {"bpb": float("nan"), "ood_tau_mean": 0.0, "episodic_gate_mean": 0.0}

    amp_ctx = make_amp_ctx(device, amp_dtype)
    total_nll = 0.0
    total_bytes = 0
    taus, epis, stats_g = [], [], []
    bs = 4 if eff_len <= 2048 else 2

    for s0 in range(0, n_seq, bs):
        s1 = min(s0 + bs, n_seq)
        xs = np.stack([arr[i * eff_len : i * eff_len + eff_len] for i in range(s0, s1)], axis=0)
        ys = np.stack([arr[i * eff_len + 1 : i * eff_len + 1 + eff_len] for i in range(s0, s1)], axis=0)
        x_t = torch.from_numpy(xs.astype(np.int64)).to(device)
        y_t = torch.from_numpy(ys.astype(np.int64)).to(device)
        with amp_ctx:
            if chunk_transformer_kv and model.cfg.backbone_type == "transformer" and eff_len > 512:
                logits, st = forward_chunked_kv_persistent_epi(model, x_t, prior if model.needs_prior() else None, kv_chunk_len=512)
            else:
                logits, st = model(x_t, prior=prior if model.needs_prior() else None)
            nll = F.cross_entropy(logits.reshape(-1, 256).float(), y_t.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_bytes += int(y_t.numel())
        taus.append(st.get("ood_tau_mean", 0.0))
        epis.append(st.get("episodic_gate_mean", 0.0))
        stats_g.append(st.get("prior_gate_mean", 0.0))

    return {
        "bpb": round((total_nll / max(total_bytes, 1)) / LN2, 4),
        "prior_gate": round(float(np.mean(stats_g)), 3),
        "epi_gate": round(float(np.mean(epis)), 3),
        "ood_tau": round(float(np.mean(taus)), 3),
    }


def load_ckpt_model(ckpt_path: Path, device: torch.device, override_ood_gate: Optional[bool] = None, override_window: Optional[int] = None) -> EPBitNetModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    if override_ood_gate is not None:
        cfg.use_ood_adaptive_gate = override_ood_gate
    if override_window is not None:
        cfg.episodic_window = override_window
    m = EPBitNetModel(cfg).to(device).eval()
    m.load_state_dict(ckpt["model_state_dict"])
    return m


# ---------------------------------------------------------------------------
# P0-1: Confound-Free Dual-Track OOD + OODGate Toggle + Window Sweep
# ---------------------------------------------------------------------------

def run_p0_1_fair_ood(root: Path, out_dir: Path, prior_full, ood_streams: Dict[str, bytes], device: torch.device) -> Dict:
    p_dir = out_dir / "p0_1_fair_ood"
    p_dir.mkdir(parents=True, exist_ok=True)
    res_path = p_dir / "fair_ood_audit.json"
    amp_dtype, _ = resolve_amp(device, "auto")

    base_v5_dir = root / "results" / "v5_phase2_local" / "part3_base12m_flagship"
    base_v4_dir = root / "results" / "v4_base_flagship"

    specs = [
        ("V4_B0_Transformer", base_v4_dir / "V4_B0_Transformer_best.pt", None),
        ("V4_B0_Plus_AntiShadow", base_v4_dir / "V4_B0_Plus_AntiShadow_best.pt", None),
        ("V5_Delta_Flat_BF16", base_v5_dir / "V5_Delta_Flat_BF16_best.pt", None),
        ("V5_Transformer_Episodic_BF16", base_v5_dir / "V5_Transformer_Episodic_BF16_best.pt", None),
        ("V5_Hippocampus_OOD_BF16", base_v5_dir / "V5_Hippocampus_OOD_BF16_best.pt", None),
        ("V5_Hippocampus_OOD_BitNet", base_v5_dir / "V5_Hippocampus_OOD_BitNet_best.pt", None),
        # Exact OODGate=False toggle ablation on the EXACT same 12M checkpoints!
        ("V5_Hippocampus_BF16_NoOODGate", base_v5_dir / "V5_Hippocampus_OOD_BF16_best.pt", False),
        ("V5_Hippocampus_BitNet_NoOODGate", base_v5_dir / "V5_Hippocampus_OOD_BitNet_best.pt", False),
    ]

    print(f"\n{'='*80}\n[P0-1] Confound-Free Dual-Track OOD (L=512 Identical & L=2048 Persistent-Episodic) + OODGate Toggle\n{'='*80}", flush=True)
    report: Dict[str, dict] = {"track_a_L512": {}, "track_b_L2048_fair": {}, "window_sweep_BitNet_L4096": {}}

    for name, path, ood_ov in specs:
        if not path.exists():
            continue
        m = load_ckpt_model(path, device, override_ood_gate=ood_ov)
        report["track_a_L512"][name] = {}
        report["track_b_L2048_fair"][name] = {}
        for dom, raw in ood_streams.items():
            report["track_a_L512"][name][dom] = eval_bpb_fair(m, prior_full, raw, seq_len=512, device=device, amp_dtype=amp_dtype, chunk_transformer_kv=False)
            report["track_b_L2048_fair"][name][dom] = eval_bpb_fair(m, prior_full, raw, seq_len=2048, device=device, amp_dtype=amp_dtype, chunk_transformer_kv=True)

        a = report["track_a_L512"][name]
        b = report["track_b_L2048_fair"][name]
        print(
            f"  [L=512 ] {name:31s} | en={a['enwik8_in']['bpb']:.4f} | py={a['python_code']['bpb']:.4f} | "
            f"json={a['json_logs']['bpb']:.4f} | zh={a['chinese_utf8']['bpb']:.4f} | tex={a['latex_paper']['bpb']:.4f}",
            flush=True,
        )
        print(
            f"  [L=2048] {name:31s} | en={b['enwik8_in']['bpb']:.4f} | py={b['python_code']['bpb']:.4f} | "
            f"json={b['json_logs']['bpb']:.4f} | zh={b['chinese_utf8']['bpb']:.4f} | tex={b['latex_paper']['bpb']:.4f} | tau={b['json_logs']['ood_tau']:.2f}",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    # Track D: Episodic Window Sensitivity Sweep on 12M BitNet (L=4096 streaming)
    print("\n  --- OnlineEpisodicPrior Window Sensitivity Sweep (12M 4.41 MB BitNet, L=4096) ---", flush=True)
    bit_path = base_v5_dir / "V5_Hippocampus_OOD_BitNet_best.pt"
    for W in (256, 512, 1024, 2048, 4096):
        m = load_ckpt_model(bit_path, device, override_window=W)
        state_kb = m.episodic_prior.state_memory_bytes(1) / 1024.0
        row = {"ring_kb": round(state_kb, 1)}
        for dom in ("enwik8_in", "python_code", "json_logs", "chinese_utf8", "latex_paper"):
            row[dom] = eval_bpb_fair(m, prior_full, ood_streams[dom], seq_len=4096, device=device, amp_dtype=amp_dtype)["bpb"]
        report["window_sweep_BitNet_L4096"][str(W)] = row
        print(
            f"  [W={W:4d} | {state_kb:5.1f} KB] en={row['enwik8_in']:.4f} | py={row['python_code']:.4f} | "
            f"json={row['json_logs']:.4f} | zh={row['chinese_utf8']:.4f} | tex={row['latex_paper']:.4f}",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# P0-2: 5-Domain x 5 Uniformly-Spaced 1 KB Bit-Exact Compression + Dict zstd
# ---------------------------------------------------------------------------

def run_p0_2_fair_ac(root: Path, out_dir: Path, splits, prior_full, ood_streams: Dict[str, bytes], device: torch.device) -> Dict:
    p_dir = out_dir / "p0_2_fair_ac"
    p_dir.mkdir(parents=True, exist_ok=True)
    res_path = p_dir / "fair_ac_5domains_25pkts.json"
    if res_path.exists():
        print(f"[RESUME] P0-2 already complete: {res_path}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    print(f"\n{'='*80}\n[P0-2] 5-Domain x 5 Uniformly-Spaced 1 KB Packets (25 Bit-Exact Round-Trips) + 1.4 MB Dict zstd\n{'='*80}", flush=True)

    # Train 1.4 MB zstd dictionary strictly on 90 MB enwik8 train split (same as V4 P0-3!)
    dict_path = p_dir / "zstd_enwik8_90m_1p4mb.dict"
    if dict_path.exists():
        zdict = zstd.ZstdCompressionDict(dict_path.read_bytes())
    else:
        print("  Training 1.4 MB zstd dictionary on 90 MB enwik8 train split ...", flush=True)
        rng_d = np.random.default_rng(42)
        n_samples = 4000
        samp_len = 4096
        starts = rng_d.integers(0, len(splits.train) - samp_len, size=n_samples)
        samples = [splits.train[int(s) : int(s) + samp_len].tobytes() for s in starts]
        zdict = zstd.train_dictionary(1_400_000, samples)
        dict_path.write_bytes(zdict.as_bytes())

    cctx_cold = zstd.ZstdCompressor(level=19)
    cctx_dict = zstd.ZstdCompressor(level=19, dict_data=zdict)
    epi_only = OnlineEpisodicPrior(window=2048, decay=0.998).to(device)

    base_v5_dir = root / "results" / "v5_phase2_local" / "part3_base12m_flagship"
    m_bf16 = load_ckpt_model(base_v5_dir / "V5_Hippocampus_OOD_BF16_best.pt", device)
    m_bit = load_ckpt_model(base_v5_dir / "V5_Hippocampus_OOD_BitNet_best.pt", device)
    m_tr = load_ckpt_model(base_v5_dir / "V5_Transformer_Episodic_BF16_best.pt", device)

    # Use full 5 MB enwik8 test for enwik8 packets so they span the whole standard test split!
    dom_sources = {
        "enwik8_test": splits.test.tobytes(),
        "python_code": ood_streams["python_code"],
        "json_logs": ood_streams["json_logs"],
        "chinese_utf8": ood_streams["chinese_utf8"],
        "latex_paper": ood_streams["latex_paper"],
    }

    pkt_len = 1024
    n_pkts = 5
    all_doms: Dict[str, dict] = {}

    for dom, raw in dom_sources.items():
        max_off = max(0, len(raw) - pkt_len)
        offsets = np.linspace(0, max_off, num=n_pkts, dtype=np.int64).tolist()
        metrics: Dict[str, List[float]] = {
            "gzip_9": [], "bzip2_9": [], "lzma_9": [], "zstd_19_cold": [], "zstd_19_dict1p4MB": [],
            "Static_Prior_1p41MB": [], "Online_Episodic_90KB": [],
            "V5_Transformer_Episodic_12M": [], "V5_Hippocampus_OOD_BF16_12M": [], "V5_Hippocampus_OOD_BitNet_4p41MB": [],
        }

        for off in offsets:
            pkt = raw[off : off + pkt_len]
            metrics["gzip_9"].append(len(zlib.compress(pkt, level=9)) * 8.0 / pkt_len)
            metrics["bzip2_9"].append(len(bz2.compress(pkt, compresslevel=9)) * 8.0 / pkt_len)
            metrics["lzma_9"].append(len(lzma.compress(pkt, preset=9)) * 8.0 / pkt_len)
            metrics["zstd_19_cold"].append(len(cctx_cold.compress(pkt)) * 8.0 / pkt_len)
            metrics["zstd_19_dict1p4MB"].append(len(cctx_dict.compress(pkt)) * 8.0 / pkt_len)
            metrics["Static_Prior_1p41MB"].append(compress_prior_only_lossless(prior_full, pkt, device)["bpb"])
            metrics["Online_Episodic_90KB"].append(compress_prior_only_lossless(epi_only, pkt, device)["bpb"])

            r_tr = compress_and_verify_lossless(m_tr, prior_full, pkt, device, max_stream_len=512, keep_episodic_on_reset=True)
            r_bf = compress_and_verify_lossless(m_bf16, prior_full, pkt, device)
            r_bt = compress_and_verify_lossless(m_bit, prior_full, pkt, device)
            assert r_tr["exact_lossless"] and r_bf["exact_lossless"] and r_bt["exact_lossless"]
            metrics["V5_Transformer_Episodic_12M"].append(r_tr["ep_bitnet_bpb"])
            metrics["V5_Hippocampus_OOD_BF16_12M"].append(r_bf["ep_bitnet_bpb"])
            metrics["V5_Hippocampus_OOD_BitNet_4p41MB"].append(r_bt["ep_bitnet_bpb"])

        summary_dom = {
            k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
            for k, v in metrics.items()
        }
        all_doms[dom] = {"n_packets": n_pkts, "pkt_bytes": pkt_len, "offsets": offsets, "summary": summary_dom}
        s = summary_dom
        print(
            f"  [AC 5x1KB] {dom:13s} | zstd={s['zstd_19_cold']['mean']:.3f} | dict_zstd={s['zstd_19_dict1p4MB']['mean']:.3f} | "
            f"Tr+Epi={s['V5_Transformer_Episodic_12M']['mean']:.3f} | V5_BF16={s['V5_Hippocampus_OOD_BF16_12M']['mean']:.3f}±{s['V5_Hippocampus_OOD_BF16_12M']['std']:.2f} | "
            f"V5_BitNet(4.4M)={s['V5_Hippocampus_OOD_BitNet_4p41MB']['mean']:.3f}±{s['V5_Hippocampus_OOD_BitNet_4p41MB']['std']:.2f}",
            flush=True,
        )

    del m_bf16, m_bit, m_tr
    torch.cuda.empty_cache()
    res_path.write_text(json.dumps(all_doms, indent=2), encoding="utf-8")
    return all_doms


# ---------------------------------------------------------------------------
# P0-4A: 12M Zero-Offline-Prior 3.00 MB BitNet + P0-4B: Real-Text Wikipedia NIAH
# ---------------------------------------------------------------------------

def generate_real_wiki_niah_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    wiki_bytes: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    overwrite_frac: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-delimiter Byte-MQAR buried inside REAL high-entropy English Wikipedia (enwik8) paragraphs!"""
    KEY_VOCAB = np.arange(128, 192, dtype=np.uint8)
    VAL_VOCAB = np.arange(192, 256, dtype=np.uint8)
    EQ_B, COL_B, SEP_B = ord("="), ord(":"), ord(" ")

    n_ov = int(round(n_pairs * overwrite_frac))
    n_writes = n_pairs + n_ov
    q_zone = n_pairs * 4 + 4
    w_zone = seq_len - q_zone - 1
    assert w_zone >= n_writes * 4

    seq_x = np.empty((batch_size, seq_len), dtype=np.uint8)
    seq_y = np.empty((batch_size, seq_len), dtype=np.uint8)
    val_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    max_wiki_start = len(wiki_bytes) - seq_len - 2

    for b in range(batch_size):
        # Sample REAL high-entropy ASCII Wikipedia text (clamp high bytes into ASCII so keys/vals 128..255 never collide!)
        st = int(rng.integers(0, max_wiki_start))
        full = (wiki_bytes[st : st + seq_len + 1] & 0x7F).copy()

        keys = rng.choice(KEY_VOCAB, size=n_pairs, replace=False)
        vals = rng.choice(VAL_VOCAB, size=n_pairs, replace=True)
        writes = [(int(keys[i]), int(vals[i])) for i in range(n_pairs)]
        latest = {int(keys[i]): int(vals[i]) for i in range(n_pairs)}
        if n_ov > 0:
            for idx in rng.choice(n_pairs, size=n_ov, replace=False):
                k = int(keys[idx])
                nv = int(rng.choice(VAL_VOCAB))
                while nv == latest[k]:
                    nv = int(rng.choice(VAL_VOCAB))
                writes.append((k, nv))
                latest[k] = nv

        total_gap = w_zone - n_writes * 4
        raw_w = rng.uniform(0.4, 1.6, size=n_writes + 1)
        gaps = np.floor(raw_w / raw_w.sum() * total_gap).astype(np.int64)
        gaps[-1] += total_gap - int(gaps.sum())

        pos = 0
        for wi, (kb, vb) in enumerate(writes):
            pos += int(gaps[wi])
            full[pos], full[pos + 1], full[pos + 2], full[pos + 3] = SEP_B, kb, EQ_B, vb
            pos += 4

        q_pos = w_zone
        for idx in rng.permutation(n_pairs):
            kb = int(keys[idx])
            vt = latest[kb]
            full[q_pos], full[q_pos + 1], full[q_pos + 2], full[q_pos + 3] = SEP_B, kb, COL_B, vt
            val_mask[b, q_pos + 2] = True
            q_pos += 4

        seq_x[b] = full[:-1]
        seq_y[b] = full[1:]

    return (
        torch.from_numpy(seq_x.astype(np.int64)).to(device),
        torch.from_numpy(seq_y.astype(np.int64)).to(device),
        torch.from_numpy(val_mask).to(device),
    )


@torch.no_grad()
def eval_real_wiki_niah(
    model: EPBitNetModel,
    seq_len: int,
    n_pairs: int,
    wiki_eval: np.ndarray,
    n_batches: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    seed: int,
    overwrite_frac: float = 0.0,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    amp_ctx = make_amp_ctx(device, amp_dtype)
    correct = total = 0
    for _ in range(n_batches):
        x, y, vm = generate_real_wiki_niah_batch(batch_size, seq_len, n_pairs, wiki_eval, rng, device, overwrite_frac=overwrite_frac)
        with amp_ctx:
            logits, _ = model(x, prior=None)
        preds = logits.argmax(dim=-1)
        correct += int((preds[vm] == y[vm]).sum().item())
        total += int(vm.sum().item())
    return round(100.0 * correct / max(total, 1), 2)


def run_p0_4_zerostatic_and_niah(root: Path, out_dir: Path, splits, prior_a, prior_b, prior_full, ood_streams: Dict[str, bytes], device: torch.device) -> Dict:
    p_dir = out_dir / "p0_4_zerostatic_niah"
    p_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype, _ = resolve_amp(device, "auto")

    # --- 4A: 12M Zero-Offline-Prior 3.00 MB BitNet ---
    print(f"\n{'='*80}\n[P0-4A] 12M Zero-Offline-Prior V5_Hippocampus_ZeroStatic_BitNet (3.00 MB TOTAL, 0 MB static table!)\n{'='*80}", flush=True)
    cfg_zs = get_v5_configs("base")["V5_Hippocampus_ZeroStatic_BitNet"]
    cfg_zs.delta_chunk_size = 64
    tcfg = TrainConfig(
        steps=2000, batch_size=16, grad_accum=2, seq_len=512, lr=1.5e-3, bitlinear_lr_mult=1.25,
        warmup_steps=100, eval_every=400, eval_batches=0, mid_eval_batches=48, save_every=400,
        resume=True, save_best=True, seed=42, amp_mode="auto",
    )
    zs_train = train_and_evaluate(cfg_zs, tcfg, splits, prior_a, prior_b, prior_full, device, p_dir)

    m_zs = load_ckpt_model(p_dir / "V5_Hippocampus_ZeroStatic_BitNet_best.pt", device)
    zs_ood_512 = {dom: eval_bpb_fair(m_zs, None, raw, 512, device, amp_dtype)["bpb"] for dom, raw in ood_streams.items()}
    zs_ood_2048 = {dom: eval_bpb_fair(m_zs, None, raw, 2048, device, amp_dtype)["bpb"] for dom, raw in ood_streams.items()}
    print(
        f"  [ZeroStatic 3.00MB] 5MB Test={zs_train['test_bpb']:.4f} | L=2048 OOD: en={zs_ood_2048['enwik8_in']:.4f} | "
        f"py={zs_ood_2048['python_code']:.4f} | json={zs_ood_2048['json_logs']:.4f} | zh={zs_ood_2048['chinese_utf8']:.4f} | tex={zs_ood_2048['latex_paper']:.4f}",
        flush=True,
    )
    del m_zs
    torch.cuda.empty_cache()

    # --- 4B: Real-Text Wikipedia Needle-in-a-Haystack (enwik8 distractors, L=256 -> 2048!) ---
    niah_path = p_dir / "real_wiki_niah.json"
    if niah_path.exists():
        print(f"[RESUME] P0-4B (Real-Wiki NIAH) already complete: {niah_path}", flush=True)
        niah_res = json.loads(niah_path.read_text(encoding="utf-8"))
    else:
        print(f"\n{'='*80}\n[P0-4B] Real-Text Wikipedia Needle-in-a-Haystack (High-Entropy enwik8 Distractors, L=256->2048)\n{'='*80}", flush=True)
        dm, nl, nh = 192, 4, 4
        steps, bs, seq_len, n_pairs = 1000, 64, 256, 20
        niah_cfgs = {
            "V5_B0_ConvTransformer": ModelConfig(
                name="V5_B0_ConvTransformer", backbone_type="transformer", use_bitlinear=False, use_short_conv=True,
                chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
                d_model=dm, n_layers=nl, n_heads=nh, ffn_mult=2.84, max_seq_len=256,
            ),
            "V4_B1_LinearSSM": ModelConfig(
                name="V4_B1_LinearSSM", backbone_type="linear_ssm", use_bitlinear=False, single_norm=True,
                chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
                d_model=dm, n_layers=nl, n_heads=nh,
            ),
            "V5_DeltaSSM_Pure": ModelConfig(
                name="V5_DeltaSSM_Pure", backbone_type="delta_ssm", use_bitlinear=False, single_norm=True,
                chunk_mode="none", use_static_prior=False, use_prior_residual=False, use_entropy_film=False,
                delta_chunk_size=64, d_model=dm, n_layers=nl, n_heads=nh,
            ),
            "V5_Hippocampus_BF16": ModelConfig(
                name="V5_Hippocampus_BF16", backbone_type="delta_ssm", use_bitlinear=False, single_norm=True,
                chunk_mode="none", use_static_prior=False, use_prior_residual=False, aux_neural_loss_weight=0.3,
                use_entropy_film=True, use_episodic_prior=True, episodic_window=2048, use_episodic_residual=True,
                episodic_dropout=0.5, episodic_gate_init_bias=-2.0, delta_chunk_size=64, d_model=dm, n_layers=nl, n_heads=nh,
            ),
            "V5_Hippocampus_BitNet": ModelConfig(
                name="V5_Hippocampus_BitNet", backbone_type="delta_ssm", use_bitlinear=True, single_norm=True,
                chunk_mode="none", use_static_prior=False, use_prior_residual=False, aux_neural_loss_weight=0.3,
                use_entropy_film=True, use_episodic_prior=True, episodic_window=2048, use_episodic_residual=True,
                episodic_dropout=0.5, episodic_gate_init_bias=-2.0, delta_chunk_size=64, d_model=dm, n_layers=nl, n_heads=nh,
            ),
        }
        wiki_train = splits.train[:10_000_000]
        wiki_test = splits.test
        niah_res: Dict[str, dict] = {}
        amp_ctx = make_amp_ctx(device, amp_dtype)

        for name, cfg in niah_cfgs.items():
            set_seed(42)
            rng = np.random.default_rng(42)
            model = EPBitNetModel(cfg).to(device)
            sz = model_size_report(model)
            lr_use = 2.5e-3 * (1.25 if cfg.use_bitlinear else 1.0)
            opt = torch.optim.AdamW(model.parameters(), lr=lr_use, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                model.train()
                lr_now = cosine_lr(step - 1, steps, lr_use, lr_use * 0.05, warmup=60)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                x, y, vm = generate_real_wiki_niah_batch(bs, seq_len, n_pairs, wiki_train, rng, device, overwrite_frac=0.25)
                opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    logits, _ = model(x, prior=None)
                    loss = F.cross_entropy(logits[vm].float(), y[vm]) + 0.05 * F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1))
                    if cfg.aux_neural_loss_weight > 0.0 and getattr(model, "_last_neural_logits", None) is not None:
                        loss = loss + cfg.aux_neural_loss_weight * F.cross_entropy(model._last_neural_logits[vm].float(), y[vm])
                        model._last_neural_logits = None
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            el = time.perf_counter() - t0
            a256 = eval_real_wiki_niah(model, 256, n_pairs, wiki_test, 12, 32, device, amp_dtype, 2001)
            a_ov = eval_real_wiki_niah(model, 256, n_pairs, wiki_test, 12, 32, device, amp_dtype, 2002, overwrite_frac=0.50)
            a512 = eval_real_wiki_niah(model, 512, n_pairs, wiki_test, 10, 16, device, amp_dtype, 2003)
            a1024 = eval_real_wiki_niah(model, 1024, n_pairs, wiki_test, 8, 8, device, amp_dtype, 2004)
            a2048 = eval_real_wiki_niah(model, 2048, n_pairs, wiki_test, 6, 4, device, amp_dtype, 2005)
            niah_res[name] = {
                "packed_mb": sz["packed_size_mb"], "train_s": round(el, 1),
                "L256": a256, "Ov50": a_ov, "L512_2x": a512, "L1024_4x": a1024, "L2048_8x": a2048,
            }
            print(
                f"  [Wiki-NIAH] {name:22s} ({el:5.1f}s, {sz['packed_size_mb']:.2f} MB) | "
                f"256={a256:5.1f}% | Ov50={a_ov:5.1f}% | 512={a512:5.1f}% | 1024={a1024:5.1f}% | 2048={a2048:5.1f}%",
                flush=True,
            )
            del model, opt
            torch.cuda.empty_cache()
        niah_path.write_text(json.dumps(niah_res, indent=2), encoding="utf-8")

    out_payload = {
        "zerostatic_12m": {
            "total_deployed_mb": zs_train["size"]["total_deployed_mb"],
            "val_bpb": zs_train["best_val_bpb"],
            "test_bpb": zs_train["test_bpb"],
            "ood_L512": zs_ood_512,
            "ood_L2048": zs_ood_2048,
        },
        "real_wiki_niah": niah_res,
    }
    (p_dir / "p0_4_summary.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


# ---------------------------------------------------------------------------
# P0-3: 3-Seed Statistical Significance (seeds 42, 137, 2026) on small6
# ---------------------------------------------------------------------------

def run_p0_3_seeds(root: Path, out_dir: Path, splits, prior_a, prior_b, prior_full, device: torch.device) -> Dict:
    p_dir = out_dir / "p0_3_seeds"
    p_dir.mkdir(parents=True, exist_ok=True)
    res_path = p_dir / "seeds_3x_summary.json"

    v5_c = get_v5_configs("small6")
    models = [
        "V5_Hippocampus_OOD_BF16",
        "V5_Abl_NoSurpriseGate_BF16",
        "V5_GLA_Episodic_BF16",
        "V5_Transformer_Episodic_BF16",
    ]
    seed42_dir = root / "results" / "v5_phase2_local" / "part2_small6_ablation"

    print(f"\n{'='*80}\n[P0-3] 3-Seed Statistical Significance (seeds 42, 137, 2026 | small6 1600 steps | Full 5 MB Test)\n{'='*80}", flush=True)
    summary: Dict[str, dict] = {}
    for name in models:
        cfg = v5_c[name]
        cfg.delta_chunk_size = 64
        test_bpbs: Dict[int, float] = {}
        val_bpbs: Dict[int, float] = {}

        # Load already-completed seed 42!
        s42_json = seed42_dir / f"{name}.json"
        if s42_json.exists():
            d42 = json.loads(s42_json.read_text(encoding="utf-8"))
            val_bpbs[42] = float(d42["best_val_bpb"])
            test_bpbs[42] = float(d42["test_bpb"])

        for seed in (137, 2026):
            tcfg = TrainConfig(
                steps=1600, batch_size=32, grad_accum=1, seq_len=512, lr=1.5e-3, bitlinear_lr_mult=1.25,
                warmup_steps=100, eval_every=400, eval_batches=0, mid_eval_batches=48, save_every=400,
                resume=True, save_best=True, seed=seed, amp_mode="auto",
            )
            r = train_and_evaluate(cfg, tcfg, splits, prior_a, prior_b, prior_full, device, p_dir, run_id=f"{name}_s{seed}")
            val_bpbs[seed] = float(r["best_val_bpb"])
            test_bpbs[seed] = float(r["test_bpb"])

        vals = [test_bpbs[s] for s in (42, 137, 2026)]
        summary[name] = {
            "seeds": test_bpbs,
            "val_seeds": val_bpbs,
            "test_mean": round(float(np.mean(vals)), 4),
            "test_std": round(float(np.std(vals, ddof=1)), 4),
        }
        print(
            f"  [3-SEED] {name:30s} | s42={test_bpbs[42]:.4f}, s137={test_bpbs[137]:.4f}, s2026={test_bpbs[2026]:.4f} "
            f"=> Test = {summary[name]['test_mean']:.4f} ± {summary[name]['test_std']:.4f}",
            flush=True,
        )

    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Unified Audit Markdown Report
# ---------------------------------------------------------------------------

def write_audit_markdown(out_dir: Path, r1: Optional[Dict], r2: Optional[Dict], r3: Optional[Dict], r4: Optional[Dict]) -> None:
    md: List[str] = ["# EP-BitNet v5-Hippocampus Reviewer-Proof Audit Report (P0-1 ~ P0-4)", ""]

    if r1:
        md += [
            "## P0-1: Confound-Free Dual-Track OOD Evaluation & OODGate Ablation (12M `base` Checkpoints)",
            "### Track A: Strict Identical Window `L=512` Across All Models",
            "| Model (12M) | `enwik8` | Python | JSON | Chinese | LaTeX |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m, d in r1["track_a_L512"].items():
            md.append(f"| `{m}` | {d['enwik8_in']['bpb']:.4f} | {d['python_code']['bpb']:.4f} | {d['json_logs']['bpb']:.4f} | {d['chinese_utf8']['bpb']:.4f} | {d['latex_paper']['bpb']:.4f} |")
        md += [
            "",
            "### Track B: Persistent-Episodic `L=2048` (Transformer resets ONLY 512 KV-Cache; keeps full 2048 Online Episodic Hippocampus!)",
            "| Model (12M) | `enwik8` | Python | JSON | Chinese | LaTeX | `tau` (JSON) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m, d in r1["track_b_L2048_fair"].items():
            md.append(f"| `{m}` | **{d['enwik8_in']['bpb']:.4f}** | **{d['python_code']['bpb']:.4f}** | **{d['json_logs']['bpb']:.4f}** | **{d['chinese_utf8']['bpb']:.4f}** | **{d['latex_paper']['bpb']:.4f}** | `{d['json_logs']['ood_tau']:.2f}` |")
        md += [
            "",
            "### Track D: `OnlineEpisodicPrior` Window Sensitivity (`4.41 MB` 12M BitNet, `L=4096`)",
            "| Window `W` | Ring State | `enwik8` | Python | JSON | Chinese | LaTeX |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for w, row in r1["window_sweep_BitNet_L4096"].items():
            md.append(f"| `{w}` | {row['ring_kb']:.1f} KB | {row['enwik8_in']:.4f} | {row['python_code']:.4f} | {row['json_logs']:.4f} | {row['chinese_utf8']:.4f} | {row['latex_paper']:.4f} |")
        md.append("")

    if r2:
        md += [
            "## P0-2: 5-Domain × 5 Uniformly-Spaced 1 KB Bit-Exact Lossless Compression (`mean ± std`, 25 Packets Verified)",
            "| Domain (5×1 KB) | `gzip -9` | `bzip2 -9` | `lzma -9` | `zstd -19` | `zstd 1.4M Dict` | `Tr+Epi (12M)` | `V5_BF16 (12M)` | **`V5_BitNet (4.41 MB)`** |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for dom, d in r2.items():
            s = d["summary"]
            md.append(
                f"| `{dom}` | {s['gzip_9']['mean']:.3f} | {s['bzip2_9']['mean']:.3f} | {s['lzma_9']['mean']:.3f} | "
                f"{s['zstd_19_cold']['mean']:.3f} | {s['zstd_19_dict1p4MB']['mean']:.3f} | "
                f"{s['V5_Transformer_Episodic_12M']['mean']:.3f} | "
                f"**{s['V5_Hippocampus_OOD_BF16_12M']['mean']:.3f}±{s['V5_Hippocampus_OOD_BF16_12M']['std']:.2f}** | "
                f"**{s['V5_Hippocampus_OOD_BitNet_4p41MB']['mean']:.3f}±{s['V5_Hippocampus_OOD_BitNet_4p41MB']['std']:.2f}** |"
            )
        md.append("")

    if r3:
        md += [
            "## P0-3: 3-Seed Statistical Significance (`small6`, 1,600 steps, Full 5 MB `enwik8` Test)",
            "| Model | Seed 42 | Seed 137 | Seed 2026 | **3-Seed Mean ± Std ↓** |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for m, d in r3.items():
            ss = d["seeds"]
            md.append(f"| `{m}` | {ss['42'] if '42' in ss else ss[42]:.4f} | {ss['137'] if '137' in ss else ss[137]:.4f} | {ss['2026'] if '2026' in ss else ss[2026]:.4f} | **{d['test_mean']:.4f} ± {d['test_std']:.4f}** |")
        md.append("")

    if r4:
        zs = r4["zerostatic_12m"]
        md += [
            "## P0-4A: 12M Zero-Offline-Prior `V5_Hippocampus_ZeroStatic_BitNet` (ONLY `3.00 MB` Total Deployed, 0 MB Static Table!)",
            f"- **Total Deployed Size**: `{zs['total_deployed_mb']:.2f} MB` (Neural 1.58-bit `3.00 MB` + Static Prior **`0.00 MB`** + Online Ring `0.09 MB`)",
            f"- **Full 5 MB `enwik8`**: Val `{zs['val_bpb']:.4f}` | **Test `{zs['test_bpb']:.4f}`**",
            f"- **Zero-Shot OOD (`L=2048`)**: `enwik8={zs['ood_L2048']['enwik8_in']:.4f}` | `Python={zs['ood_L2048']['python_code']:.4f}` | `JSON={zs['ood_L2048']['json_logs']:.4f}` | `Chinese={zs['ood_L2048']['chinese_utf8']:.4f}` | `LaTeX={zs['ood_L2048']['latex_paper']:.4f}`",
            "",
            "## P0-4B: Real-Text Wikipedia Needle-in-a-Haystack (`enwik8` High-Entropy Distractors, `L_train=256`, `K=20`)",
            "| Model | Packed MB | `L=256` | `Overwrite 50%` | `2x (L=512)` | `4x (L=1024)` | `8x (L=2048)` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m, d in r4["real_wiki_niah"].items():
            md.append(
                f"| `{m}` | {d['packed_mb']:.2f} | **{d['L256']:.1f}%** | **{d['Ov50']:.1f}%** | "
                f"**{d['L512_2x']:.1f}%** | **{d['L1024_4x']:.1f}%** | **{d['L2048_8x']:.1f}%** |"
            )
        md.append("")

    path = out_dir / "V5_AUDIT_SUMMARY.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[SAVED AUDIT SUMMARY] {path}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="EP-BitNet v5-Hippocampus Reviewer-Proof Audit Suite (P0-1..P0-4)")
    parser.add_argument("--out-dir", type=str, default="results/v5_phase2_audit")
    parser.add_argument("--parts", type=str, default="fair_ood,zerostatic_niah,fair_ac,seeds")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = load_enwik8_splits(root / "data", train_bytes=90_000_000, val_bytes=5_000_000, test_bytes=5_000_000)
    prior_a, prior_b, prior_full = build_or_load_compact_oof_priors(
        train_data=splits.train, fold_split_idx=splits.fold_split_idx,
        cache_dir=root / "data" / "prior_cache", tag="enwik8_90m",
        max_k2=8192, max_k3=16384, max_k4=16384, top_k=12,
    )
    prior_a, prior_b, prior_full = prior_a.to(device), prior_b.to(device), prior_full.to(device)
    ood_streams = load_rich_ood_corpora(root, splits.test)

    r1 = r2 = r3 = r4 = None
    if "fair_ood" in parts:
        r1 = run_p0_1_fair_ood(root, out_dir, prior_full, ood_streams, device)
    if "zerostatic_niah" in parts:
        r4 = run_p0_4_zerostatic_and_niah(root, out_dir, splits, prior_a, prior_b, prior_full, ood_streams, device)
    if "fair_ac" in parts:
        r2 = run_p0_2_fair_ac(root, out_dir, splits, prior_full, ood_streams, device)
    if "seeds" in parts:
        r3 = run_p0_3_seeds(root, out_dir, splits, prior_a, prior_b, prior_full, device)

    # Auto-load any previously finished audit parts for unified markdown
    if r1 is None and (out_dir / "p0_1_fair_ood" / "fair_ood_audit.json").exists():
        r1 = json.loads((out_dir / "p0_1_fair_ood" / "fair_ood_audit.json").read_text(encoding="utf-8"))
    if r2 is None and (out_dir / "p0_2_fair_ac" / "fair_ac_5domains_25pkts.json").exists():
        r2 = json.loads((out_dir / "p0_2_fair_ac" / "fair_ac_5domains_25pkts.json").read_text(encoding="utf-8"))
    if r3 is None and (out_dir / "p0_3_seeds" / "seeds_3x_summary.json").exists():
        r3 = json.loads((out_dir / "p0_3_seeds" / "seeds_3x_summary.json").read_text(encoding="utf-8"))
    if r4 is None and (out_dir / "p0_4_zerostatic_niah" / "p0_4_summary.json").exists():
        r4 = json.loads((out_dir / "p0_4_zerostatic_niah" / "p0_4_summary.json").read_text(encoding="utf-8"))

    write_audit_markdown(out_dir, r1, r2, r3, r4)
    print("=== ALL REQUESTED V5 AUDIT PARTS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
