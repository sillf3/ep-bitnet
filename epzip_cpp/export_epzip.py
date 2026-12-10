"""Export trained EP-BitNet v5-Hippocampus 1.58-bit checkpoints + compact static prior
into a single self-contained binary `.epzmodel` file with REAL 2-bit packed ternary weights.

Binary format (EPZ1, little-endian):
  - Magic: b"EPZ1" (4 bytes)
  - Header struct (fixed fields: architecture hyperparams, OOD gate hyperparams, prior meta)
  - Static CompactByteNgramPrior buffers (exact V4 1.41 MB layout: base_logp_q, topk_ids,
    topk_logp_q, tail_logp_fp32, all_entropy_fp32, map2, keys3, keys4)
  - Non-quantized global weights (FP32): byte_emb, ent_in_proj, final_norm, lm_head,
    prior_gate MLP, episodic_gate MLP
  - Per-layer weights (for layer 0 .. n_layers-1):
      * Norms, short_conv, decay/eta/ent_gate projs, FiLM1 & FiLM2 MLPs, out_norm (FP32)
      * 8 BitLinear matrices stored as REAL 2-bit packed bytes (4 ternary weights per uint8,
        encoding u = w + 1 in {0, 1, 2} for w in {-1, 0, +1}) + FP32 absmean scale gamma:
          q_proj, k_proj, v_proj, g_proj, o_proj, ffn.gate_proj, ffn.up_proj, ffn.down_proj
        (plus ffn.down_proj.norm FP32)
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.prior import CompactByteNgramPrior


def quantize_and_pack_2bit(w: torch.Tensor, eps: float = 1e-5) -> Tuple[bytes, float, np.ndarray]:
    """Quantize FP32 weight (out_f, in_f) to ternary {-1, 0, +1} and pack 4 weights per uint8.

    Encoding: u = w_tern + 1 in {0, 1, 2}.
    Byte layout (row-major): byte[t] = u[4t] | (u[4t+1] << 2) | (u[4t+2] << 4) | (u[4t+3] << 6).
    """
    wf = w.detach().cpu().float()
    out_f, in_f = wf.shape
    assert in_f % 64 == 0, f"in_features ({in_f}) must be divisible by 64"
    gamma = float(wf.abs().mean().clamp(min=eps).item())
    w_tern = torch.clamp(torch.round(wf / gamma), -1.0, 1.0).to(torch.int8).numpy()  # {-1, 0, +1}
    u = (w_tern + 1).astype(np.uint8).reshape(out_f, in_f // 4, 4)
    packed = (u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)).astype(np.uint8)
    return packed.tobytes(), gamma, w_tern


def f32_bytes(t: torch.Tensor) -> bytes:
    return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32).tobytes()


def export_model(
    ckpt_path: Path,
    prior_path: Path,
    out_path: Path,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_cfg"]
    sd = ckpt["model_state_dict"]

    assert cfg["backbone_type"] == "delta_ssm", f"Expected delta_ssm, got {cfg['backbone_type']}"
    assert cfg["use_bitlinear"], "Expected use_bitlinear=True checkpoint"
    assert cfg["single_norm"], "Expected single_norm=True checkpoint"
    assert not cfg["use_entropy_mod"], "Expected flat (non-MoD) V5 Hippocampus checkpoint"

    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    ffn_hidden = int(sd["blocks.0.ffn.gate_proj.weight"].shape[0])
    vocab_size = int(cfg["vocab_size"])
    ent_dim = int(sd["ent_in_proj.weight"].shape[1])

    use_static = 1 if cfg.get("use_static_prior", True) else 0
    use_episodic = 1 if cfg.get("use_episodic_prior", False) else 0
    use_ood_gate = 1 if cfg.get("use_ood_adaptive_gate", False) else 0
    episodic_window = int(cfg.get("episodic_window", 2048))
    episodic_decay = float(cfg.get("episodic_decay", 0.998))
    ood_ema_rho = float(cfg.get("ood_ema_rho", 0.96))
    ood_gate_threshold = float(cfg.get("ood_gate_threshold", 1.4))
    ood_gate_slope = float(cfg.get("ood_gate_slope", 2.5))
    ood_neural_damp = float(cfg.get("ood_neural_damp", 0.55))
    fix_episodic_entropy = 1 if cfg.get("fix_episodic_entropy", False) else 0
    episodic_long_order3 = 1 if cfg.get("episodic_long_order3", False) else 0
    epz2_flags = fix_episodic_entropy | (episodic_long_order3 << 1)
    ood_src_str = str(cfg.get("ood_gate_source", "auto"))
    if ood_src_str == "neural" or (ood_src_str == "auto" and not use_static):
        ood_gate_source = 1
    else:
        ood_gate_source = 0
    episodic_long_window = int(cfg.get("episodic_long_window", 0))
    episodic_long_decay = float(cfg.get("episodic_long_decay", 0.99998))

    prior = CompactByteNgramPrior.load(prior_path, map_location="cpu") if (use_static and prior_path is not None) else None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bit_bytes_total = 0
    misc_bytes_total = 0
    prior_bytes_total = 0

    use_epz2 = bool(epz2_flags or ood_gate_source == 1 or episodic_long_window > 0)
    with open(out_path, "wb") as f:
        # Magic + Version (EPZ1 for legacy V5, EPZ2 for V5.1 + Dual-Scale + Neural OOD)
        f.write(b"EPZ2" if use_epz2 else b"EPZ1")
        # 12 int32 + 5 float32
        header_i = struct.pack(
            "<12i",
            d_model,
            n_layers,
            n_heads,
            ffn_hidden,
            vocab_size,
            ent_dim,
            use_static,
            use_episodic,
            use_ood_gate,
            episodic_window,
            int(prior.num_rows()) if prior is not None else 0,
            int(prior.top_k) if prior is not None else 0,
        )
        header_f = struct.pack(
            "<5f",
            episodic_decay,
            ood_ema_rho,
            ood_gate_threshold,
            ood_gate_slope,
            ood_neural_damp,
        )
        f.write(header_i)
        f.write(header_f)
        if use_epz2:
            f.write(struct.pack("<3if", epz2_flags, ood_gate_source, episodic_long_window, episodic_long_decay))

        # Static CompactByteNgramPrior section
        if prior is not None:
            p_start = f.tell()
            r_hi = int(prior.topk_ids.size(0))
            k3 = int(prior.keys3.numel())
            k4 = int(prior.keys4.numel())
            f.write(
                struct.pack(
                    "<5i5f",
                    r_hi,
                    k3,
                    k4,
                    int(prior.row_off_3),
                    int(prior.row_off_4),
                    float(prior.surprise_threshold),
                    float(prior.mean_surprise),
                    float(prior.std_surprise),
                    float(prior.mean_entropy),
                    float(prior.std_entropy),
                )
            )
            f.write(np.ascontiguousarray(prior.base_logp_q.numpy(), dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(prior.topk_ids.numpy(), dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(prior.topk_logp_q.numpy(), dtype=np.uint8).tobytes())
            # Store tail_logp & all_entropy as exact IEEE float16 bits (uint16) to preserve 1.41 MB size!
            f.write(np.ascontiguousarray(prior.tail_logp.numpy(), dtype=np.float16).view(np.uint16).tobytes())
            f.write(np.ascontiguousarray(prior.all_entropy.numpy(), dtype=np.float16).view(np.uint16).tobytes())
            f.write(np.ascontiguousarray(prior.map2.numpy(), dtype=np.int16).tobytes())
            f.write(np.ascontiguousarray(prior.keys3.numpy(), dtype=np.int32).tobytes())
            f.write(np.ascontiguousarray(prior.keys4.numpy(), dtype=np.int32).tobytes())
            prior_bytes_total = f.tell() - p_start

        # Global non-quantized FP32 weights
        m_start = f.tell()
        for key in (
            "byte_emb.weight",
            "ent_in_proj.weight",
            "ent_in_proj.bias",
            "final_norm.weight",
            "lm_head.weight",
        ):
            f.write(f32_bytes(sd[key]))

        # Prior gate & episodic gate MLPs
        if use_static:
            for key in ("prior_gate.0.weight", "prior_gate.0.bias", "prior_gate.2.weight", "prior_gate.2.bias"):
                f.write(f32_bytes(sd[key]))
        if use_episodic:
            for key in ("episodic_gate.0.weight", "episodic_gate.0.bias", "episodic_gate.2.weight", "episodic_gate.2.bias"):
                f.write(f32_bytes(sd[key]))
        misc_bytes_total += f.tell() - m_start

        # Per-layer weights
        for i in range(n_layers):
            p = f"blocks.{i}"
            m0 = f.tell()
            for key in (
                f"{p}.norm1.weight",
                f"{p}.norm2.weight",
                f"{p}.mixer.short_conv.conv.weight",  # (D, 1, 4) -> contiguous (D, 4)
                f"{p}.mixer.short_conv.conv.bias",
                f"{p}.mixer.conv_norm.weight",
                f"{p}.mixer.decay_proj.weight",
                f"{p}.mixer.decay_proj.bias",
                f"{p}.mixer.eta_proj.weight",
                f"{p}.mixer.eta_proj.bias",
                f"{p}.mixer.ent_gate_proj.weight",
                f"{p}.mixer.ent_gate_proj.bias",
                f"{p}.mixer.out_norm.weight",
                f"{p}.ffn.down_proj.norm.weight",
                f"{p}.film1.net.0.weight",
                f"{p}.film1.net.0.bias",
                f"{p}.film1.net.2.weight",
                f"{p}.film1.net.2.bias",
                f"{p}.film2.net.0.weight",
                f"{p}.film2.net.0.bias",
                f"{p}.film2.net.2.weight",
                f"{p}.film2.net.2.bias",
            ):
                f.write(f32_bytes(sd[key]))
            misc_bytes_total += f.tell() - m0

            # 8 real 2-bit packed BitLinear matrices + FP32 scale gamma
            b0 = f.tell()
            for mkey in (
                f"{p}.mixer.q_proj.weight",
                f"{p}.mixer.k_proj.weight",
                f"{p}.mixer.v_proj.weight",
                f"{p}.mixer.g_proj.weight",
                f"{p}.mixer.o_proj.weight",
                f"{p}.ffn.gate_proj.weight",
                f"{p}.ffn.up_proj.weight",
                f"{p}.ffn.down_proj.weight",
            ):
                packed, gamma, _ = quantize_and_pack_2bit(sd[mkey])
                f.write(struct.pack("<f", gamma))
                f.write(packed)
            bit_bytes_total += f.tell() - b0

    total_bytes = out_path.stat().st_size
    info = {
        "out_path": str(out_path),
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "ffn_hidden": ffn_hidden,
        "bitlinear_2bit_mb": round(bit_bytes_total / (1024**2), 3),
        "misc_fp32_mb": round(misc_bytes_total / (1024**2), 3),
        "static_prior_mb": round(prior_bytes_total / (1024**2), 3),
        "total_file_mb": round(total_bytes / (1024**2), 3),
    }
    print(
        f"[export] Wrote {out_path} ({info['total_file_mb']:.3f} MB total = "
        f"{info['bitlinear_2bit_mb']:.3f} MB 2-bit BitLinear + "
        f"{info['misc_fp32_mb']:.3f} MB misc FP32 + "
        f"{info['static_prior_mb']:.3f} MB static prior)"
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export V5-Hippocampus BitNet to binary .epzmodel")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--prior", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    prior_p = Path(args.prior) if args.prior else None
    export_model(Path(args.ckpt), prior_p, Path(args.out))


if __name__ == "__main__":
    main()
