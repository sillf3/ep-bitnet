"""Unified Byte-Level Model supporting all V1-V4 Configurations.

Covers:
  - V1 (7 configs): B0_Transformer, B1_LinearSSM, F0_EPBitNet, A1-A4
  - V2 (4 configs): V2A-V2D (Flat & Causal Entropy-MoD)
  - V3 (5 configs): V3A-V3E (Anti-Shadowing Prior-Dropout + Aux Loss)
  - V4 (13 configs): Compact 1.4MB Prior + single_norm BitLinear + delta_t Entropy-MoD
                     + B0_Plus_AntiShadow + RandomMoD + Dense4L + 4 single-factor ablations
                     + True O(1) streaming forward_step() inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)

from .backbone import (
    CausalDepthwiseConv1d,
    EntropyFiLM,
    LinearSSMBlock,
    SwiGLUFFN,
    TransformerBlock,
)
from .hippocampus import OnlineEpisodicPrior, SurpriseGatedDeltaBlock
from .v6_reasoner import SequentialByteMTP, SurpriseManifoldHC, TopDownFeedbackBridge
from .bitlinear import RMSNorm, make_linear
from .chunking import (
    CausalPatcher,
    compute_entropy_boundaries,
    compute_fixed_boundaries,
)


@dataclass
class ModelConfig:
    """Configuration defining any baseline or ablation variant."""

    name: str
    backbone_type: str = "linear_ssm"     # "transformer" or "linear_ssm"
    use_bitlinear: bool = True            # 1.58-bit ternary weights vs BF16
    single_norm: bool = False             # V4: avoid double RMSNorm after block norm+EntropyFiLM
    chunk_mode: str = "entropy"           # "none", "entropy", "fixed"
    fixed_stride: int = 4                 # used when chunk_mode == "fixed"
    max_chunk_len: int = 8                # cap for entropy chunking
    use_prior_residual: bool = True       # add gated log P_stat to final logits
    prior_dropout: float = 0.0            # V3/V4: randomly drop prior residual during training
    aux_neural_loss_weight: float = 0.0   # V3/V4: unshadowed CE loss directly on pure neural logits
    prior_gate_init_bias: float = 0.0     # V3/V4: negative bias starts neural-first (no early crutch)
    use_entropy_film: bool = True         # inject entropy/probability FiLM & gate mod in each layer
    use_entropy_mod: bool = False         # V2-V4: strictly causal Entropy-Bypass Mixture-of-Depths
    use_mod_delta_t: bool = False         # V4: inject continuous-time delta_t decay & feature in MoD
    mod_routing_mode: str = "entropy"     # "entropy" or "random" (V4 Random-MoD control)
    random_mod_rate: float = 0.50         # active fraction when mod_routing_mode == "random"
    mod_threshold: float = 0.0            # causal threshold on 0.5*(S_norm + H_norm)

    # V5: Hippocampus (Complementary Learning Systems — Fast Episodic + Surprise-Gated Delta)
    use_short_conv: bool = False          # Optional short_conv(k=4) on TransformerBlock for fair MQAR control
    use_static_prior: bool = True         # False => zero offline prior (pure online/neural)
    use_episodic_prior: bool = False      # Nonparametric O(1) OnlineEpisodicPrior
    episodic_window: int = 2048           # O(1) rolling ring buffer window size (~90 KB at B=1)
    episodic_decay: float = 0.998         # Per-byte exponential recency decay
    use_episodic_residual: bool = False   # Learned Episodic Gate lam_epi * log P_epi
    episodic_dropout: float = 0.5         # Episodic Anti-Shadowing dropout during training
    episodic_gate_init_bias: float = -2.0 # Neural-first init for episodic fusion gate
    delta_chunk_size: int = 32            # Chunk size for chunkwise_gated_delta_rule
    use_ood_adaptive_gate: bool = False   # V5 Phase 2: causal surprise-gap EMA OOD gate calibration
    ood_ema_rho: float = 0.96             # EMA retention (~17-byte half-life) for S_ref - S_epi
    ood_gate_threshold: float = 1.4       # Bits of episodic advantage above which OOD shift triggers (0 in-domain tax!)
    ood_gate_slope: float = 2.5           # Sigmoid sharpness for tau_t = sigmoid(slope * (ema_d - thr))
    ood_neural_damp: float = 0.55         # Cooling factor on overconfident in-domain neural logits under extreme OOD

    # V5.1: Exact h_epi Shannon entropy fix, Neural-Surprise OOD Gate (ZeroStatic), Dual-Scale Long-Range Hippocampus
    fix_episodic_entropy: bool = False    # True => exact Shannon entropy (-(p*log2 p).sum()).clamp(0,8)
    episodic_long_window: int = 0         # Tier-2 O(1) long-range hippocampus window (e.g., 65536 = 64 KB)
    episodic_long_decay: float = 0.99998  # Tier-2 exponential recency decay (half-life ~34.7 KB)
    ood_gate_source: str = "auto"         # "auto" (static if present else neural), "static", or "neural"

    # V6: Reasoner (Surprise-mHC + Shared-Weight Recurrent Reasoning Loops + Sequential Byte-MTP + Tier-2 3L)
    episodic_long_order3: bool = False    # V6 bonus: Tier-2 disjoint 3L (1 UTF-8 Chinese char = 3 bytes!)
    use_mhc: bool = False                 # Module A: Surprise-Modulated Manifold-Constrained Hyper-Connections
    mhc_streams: int = 4                  # Parallel residual streams K (Stream 0=anchor, K-1=scratchpad)
    mhc_sinkhorn_iters: int = 4           # Log-domain Sinkhorn-Knopp iterations (spectral norm <= 1.0)
    reasoning_loops: int = 1              # Module B: Shared-weight recurrent reasoning passes R (1=V5.1)
    loop_aux_loss_weight: float = 0.0     # Deep supervision auxiliary loss weight on loops r < R-1
    loop_early_exit_thr: float = -1.0     # Optional inference-only surprise-gated early exit (>=0 active)
    mtp_num_heads: int = 0                # Module C: Sequential Byte-MTP heads (3 => MTP-4: t+1..t+4)
    mtp_loss_weight: float = 0.0          # Auxiliary loss weight for MTP heads during training

    vocab_size: int = 256
    d_model: int = 384
    d_local: int = 192
    n_layers: int = 6
    n_heads: int = 6
    ffn_mult: float = 2.667               # SwiGLU hidden dim ~= round(d * ffn_mult / 32) * 32
    local_enc_layers: int = 2
    local_dec_layers: int = 2
    chunk_attn_size: int = 64
    max_seq_len: int = 1024

    def ffn_hidden(self, d: int) -> int:
        raw = int(d * self.ffn_mult)
        return max(64, ((raw + 31) // 32) * 32)

    def to_dict(self) -> dict:
        return asdict(self)


SCALE_PRESETS = {
    "small":  {"d_model": 256, "d_local": 128, "n_layers": 4, "n_heads": 4, "hier_layers": 4},   # ~3.6M
    "small6": {"d_model": 256, "d_local": 128, "n_layers": 6, "n_heads": 4, "hier_layers": 5},   # ~5.1M (exact 6L MoD vs 4L Dense = 66.7%)
    "base":   {"d_model": 384, "d_local": 192, "n_layers": 6, "n_heads": 6, "hier_layers": 5},   # ~11.9M
    "large":  {"d_model": 512, "d_local": 256, "n_layers": 8, "n_heads": 8, "hier_layers": 7},   # ~28.5M
}


def get_v4_configs(scale: str = "small6") -> Dict[str, ModelConfig]:
    """Return the complete 13-variant V4 benchmark & reviewer-control suite."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_PRESETS.keys())}")
    sp = SCALE_PRESETS[scale]
    dm, nl, nh = sp["d_model"], sp["n_layers"], sp["n_heads"]
    dense_iso_layers = max(2, nl - (nl - 2) // 2)  # 6L -> 4L (exact 66.7% Iso-FLOP match for 50% middle MoD)

    return {
        # --- Gold & Fair-Prior Baselines ---
        "V4_B0_Transformer": ModelConfig(
            name="V4_B0_Transformer",
            backbone_type="transformer",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=2.84,
        ),
        "V4_B0_Plus_AntiShadow": ModelConfig(
            name="V4_B0_Plus_AntiShadow",
            backbone_type="transformer",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=2.84,
        ),
        "V4_B1_LinearSSM": ModelConfig(
            name="V4_B1_LinearSSM",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # --- V4 Core Architecture Variants ---
        "V4_Flat_BF16": ModelConfig(
            name="V4_Flat_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_MoD_BF16": ModelConfig(
            name="V4_MoD_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            use_mod_delta_t=True,
            mod_routing_mode="entropy",
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_MoD_NoDeltaT_BF16": ModelConfig(
            name="V4_MoD_NoDeltaT_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            use_mod_delta_t=False,
            mod_routing_mode="entropy",
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_RandomMoD_BF16": ModelConfig(
            name="V4_RandomMoD_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            use_mod_delta_t=True,
            mod_routing_mode="random",
            random_mod_rate=0.48,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_Dense4L_BF16": ModelConfig(
            name="V4_Dense4L_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=dense_iso_layers,
            n_heads=nh,
        ),
        "V4_MoD_BitNet": ModelConfig(
            name="V4_MoD_BitNet",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            use_mod_delta_t=True,
            mod_routing_mode="entropy",
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_MoD_NoDeltaT_BitNet": ModelConfig(
            name="V4_MoD_NoDeltaT_BitNet",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            use_mod_delta_t=False,
            mod_routing_mode="entropy",
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # --- Single-Factor Anti-Shadowing & FiLM Decomposition Ablations ---
        "V4_Abl_NaiveCrutch": ModelConfig(
            name="V4_Abl_NaiveCrutch",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.0,
            aux_neural_loss_weight=0.0,
            prior_gate_init_bias=0.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_Abl_NoInitBias": ModelConfig(
            name="V4_Abl_NoInitBias",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=0.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_Abl_NoPriorDrop": ModelConfig(
            name="V4_Abl_NoPriorDrop",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.0,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_Abl_NoAuxLoss": ModelConfig(
            name="V4_Abl_NoAuxLoss",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.0,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V4_Abl_FiLMOnly": ModelConfig(
            name="V4_Abl_FiLMOnly",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_prior_residual=False,
            prior_dropout=0.0,
            aux_neural_loss_weight=0.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
    }


def get_v5_configs(scale: str = "small6") -> Dict[str, ModelConfig]:
    """Return V5-Hippocampus Complementary Learning Systems (CLS) benchmark suite."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_PRESETS.keys())}")
    sp = SCALE_PRESETS[scale]
    dm, nl, nh = sp["d_model"], sp["n_layers"], sp["n_heads"]

    return {
        # Pure neural Gated Delta Rule (no static or episodic prior — clean neural control)
        "V5_DeltaSSM_Pure": ModelConfig(
            name="V5_DeltaSSM_Pure",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            use_episodic_prior=False,
            use_episodic_residual=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Gated Delta + V4 Static Prior (isolates upgrading GLA -> Delta on enwik8)
        "V5_Delta_Flat_BF16": ModelConfig(
            name="V5_Delta_Flat_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=False,
            use_episodic_residual=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Full V5-Hippocampus (BF16): Static 1.41MB + Online Episodic + Surprise-Gated Delta + Anti-Shadowing
        "V5_Hippocampus_BF16": ModelConfig(
            name="V5_Hippocampus_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Full V5-Hippocampus (1.58-bit Slow Neocortex + Fast Delta Hippocampus + Online Episodic)
        "V5_Hippocampus_BitNet": ModelConfig(
            name="V5_Hippocampus_BitNet",
            backbone_type="delta_ssm",
            use_bitlinear=True,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Zero-Offline-Prior Hippocampus (Online Episodic + Surprise-Gated Delta, 0 MB static table!)
        "V5_Hippocampus_ZeroStatic": ModelConfig(
            name="V5_Hippocampus_ZeroStatic",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            aux_neural_loss_weight=0.5,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Zero-Offline-Prior 1.58-bit Hippocampus (for synthetic MQAR / ultra-compact OOD)
        "V5_Hippocampus_ZeroStatic_BitNet": ModelConfig(
            name="V5_Hippocampus_ZeroStatic_BitNet",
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
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Ablation: Naive Episodic Crutch (no episodic_dropout, no aux_loss, b0=0) -> tests Episodic Shadowing!
        "V5_Abl_NaiveEpisodic": ModelConfig(
            name="V5_Abl_NaiveEpisodic",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.0,
            aux_neural_loss_weight=0.0,
            prior_gate_init_bias=0.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.0,
            episodic_gate_init_bias=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # --- V5 Phase 2: Asymmetric OOD Gate Calibration + 2x2 Orthogonal Factor Controls ---
        # Full V5 Phase 2 Flagship (BF16): Delta + Static + Online Episodic + Dual Anti-Shadowing + OOD Gate
        "V5_Hippocampus_OOD_BF16": ModelConfig(
            name="V5_Hippocampus_OOD_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # Full V5 Phase 2 Flagship (1.58-bit Slow Neocortex + Hippocampus + OOD Gate)
        "V5_Hippocampus_OOD_BitNet": ModelConfig(
            name="V5_Hippocampus_OOD_BitNet",
            backbone_type="delta_ssm",
            use_bitlinear=True,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # 2x2 Factor Control #1: V4 Additive GLA + Online Episodic + OOD Gate (isolates GLA vs Delta!)
        "V5_GLA_Episodic_BF16": ModelConfig(
            name="V5_GLA_Episodic_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        # 2x2 Factor Control #2: Cross-Architecture Universality (RoPE Transformer + Online Episodic + OOD Gate!)
        "V5_Transformer_Episodic_BF16": ModelConfig(
            name="V5_Transformer_Episodic_BF16",
            backbone_type="transformer",
            use_bitlinear=False,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=2.84,
        ),
        # 2x2 Factor Control #3: Delta + Episodic WITHOUT EntropyFiLM / Surprise Gating on Delta eta & alpha
        "V5_Abl_NoSurpriseGate_BF16": ModelConfig(
            name="V5_Abl_NoSurpriseGate_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=False,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
    }


def get_v51_configs(scale: str = "base") -> Dict[str, ModelConfig]:
    """Return V5.1 Scaling, h_epi Fix, Neural-OOD ZeroStatic, Dual-Scale 64KB & External Architecture Baselines."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_PRESETS.keys())}")
    sp = SCALE_PRESETS[scale]
    dm, nl, nh = sp["d_model"], sp["n_layers"], sp["n_heads"]
    # Ensure ffn_hidden is a multiple of 64 for AVX-512/AVX2/Triton alignment across ALL scales (large: 512*2.75=1408)
    ffn_m = 2.75 if scale == "large" else 2.667
    tf_ffn_m = 2.875 if scale == "large" else 2.84

    return {
        # --- V5.1 Flagships (Exact h_epi + Dual-Scale 64KB Hippocampus + OOD Gate) ---
        "V51_Hipp_BF16": ModelConfig(
            name="V51_Hipp_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            fix_episodic_entropy=True,
            episodic_long_window=65536,
            episodic_long_decay=0.99998,
            ood_gate_source="static",
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        "V51_Hipp_BitNet": ModelConfig(
            name="V51_Hipp_BitNet",
            backbone_type="delta_ssm",
            use_bitlinear=True,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            fix_episodic_entropy=True,
            episodic_long_window=65536,
            episodic_long_decay=0.99998,
            ood_gate_source="static",
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        # --- V5.1 ZeroStatic (<3 MB 1.58-bit, 0 MB static table!) with Neural-Surprise OOD Gate ---
        "V51_ZeroStatic_BitNet": ModelConfig(
            name="V51_ZeroStatic_BitNet",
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
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            ood_gate_source="neural",
            ood_gate_threshold=0.8,
            ood_gate_slope=2.5,
            ood_neural_damp=0.55,
            fix_episodic_entropy=True,
            episodic_long_window=65536,
            episodic_long_decay=0.99998,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        "V51_ZeroStatic_BF16": ModelConfig(
            name="V51_ZeroStatic_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            aux_neural_loss_weight=0.5,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            ood_gate_source="neural",
            ood_gate_threshold=0.8,
            ood_gate_slope=2.5,
            ood_neural_damp=0.55,
            fix_episodic_entropy=True,
            episodic_long_window=65536,
            episodic_long_decay=0.99998,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        # --- Single-Variable Controlled Ablations: Exact h_epi Fix (Short-Only W=2048) ---
        "V51_Abl_HepiLegacy_BF16": ModelConfig(
            name="V51_Abl_HepiLegacy_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            fix_episodic_entropy=False,
            episodic_long_window=0,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        "V51_Abl_HepiFixed_BF16": ModelConfig(
            name="V51_Abl_HepiFixed_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            fix_episodic_entropy=True,
            episodic_long_window=0,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        # --- External Architecture Baselines (Matched Parameters & Exact Same Token Budget) ---
        # Gated DeltaNet (Yang et al., ICLR 2025): ShortConv + L2-norm Q/K + Gated Delta Rule + SwiGLU (no priors/FiLM)
        "Ext_GatedDeltaNet_BF16": ModelConfig(
            name="Ext_GatedDeltaNet_BF16",
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            use_episodic_prior=False,
            use_episodic_residual=False,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        # Gated Linear Attention (Yang et al., ICML 2024): pure neural linear SSM baseline
        "Ext_GLA_BF16": ModelConfig(
            name="Ext_GLA_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            use_episodic_prior=False,
            use_episodic_residual=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        ),
        # Standard RoPE Transformer (LLaMA-style RMSNorm + RoPE + SwiGLU, pure neural)
        "Ext_RoPE_Transformer_BF16": ModelConfig(
            name="Ext_RoPE_Transformer_BF16",
            backbone_type="transformer",
            use_bitlinear=False,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            use_episodic_prior=False,
            use_episodic_residual=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=tf_ffn_m,
            max_seq_len=2048,
        ),
    }


def get_v6_configs(scale: str = "base") -> Dict[str, ModelConfig]:
    """Return V6-Reasoner ablation, flagship, and Track-1 pure-reasoning configs."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_PRESETS.keys())}")
    sp = SCALE_PRESETS[scale]
    dm, nl, nh = sp["d_model"], sp["n_layers"], sp["n_heads"]
    ffn_m = 2.75 if scale == "large" else 2.667

    def _base_v6(name: str, **overrides) -> ModelConfig:
        kw = dict(
            name=name,
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=True,
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_episodic_prior=True,
            use_episodic_residual=True,
            episodic_dropout=0.5,
            episodic_gate_init_bias=-2.0,
            use_ood_adaptive_gate=True,
            fix_episodic_entropy=True,
            episodic_long_window=65536,
            episodic_long_decay=0.99998,
            episodic_long_order3=True,
            ood_gate_source="static",
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        )
        kw.update(overrides)
        return ModelConfig(**kw)

    def _pure_v6(name: str, **overrides) -> ModelConfig:
        kw = dict(
            name=name,
            backbone_type="delta_ssm",
            use_bitlinear=False,
            single_norm=True,
            chunk_mode="none",
            use_static_prior=False,
            use_prior_residual=False,
            use_entropy_film=False,
            use_episodic_prior=False,
            use_episodic_residual=False,
            delta_chunk_size=64,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=ffn_m,
            max_seq_len=2048,
        )
        kw.update(overrides)
        return ModelConfig(**kw)

    return {
        # --- Track 2: enwik8 & Public OOD Ablations & Flagships ---
        "V6_Abl_mHC_BF16": _base_v6(
            "V6_Abl_mHC_BF16",
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=4,
            reasoning_loops=1,
            mtp_num_heads=0,
        ),
        "V6_Abl_MTP4_BF16": _base_v6(
            "V6_Abl_MTP4_BF16",
            use_mhc=False,
            reasoning_loops=1,
            mtp_num_heads=3,
            mtp_loss_weight=0.3,
        ),
        "V6_Abl_mHC_LoopR2_BF16": _base_v6(
            "V6_Abl_mHC_LoopR2_BF16",
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=4,
            reasoning_loops=2,
            loop_aux_loss_weight=0.1,
            mtp_num_heads=0,
        ),
        "V6_Full_BF16": _base_v6(
            "V6_Full_BF16",
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=4,
            reasoning_loops=2,
            loop_aux_loss_weight=0.1,
            mtp_num_heads=3,
            mtp_loss_weight=0.3,
        ),
        "V6_Full_BitNet": _base_v6(
            "V6_Full_BitNet",
            use_bitlinear=True,
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=4,
            reasoning_loops=2,
            loop_aux_loss_weight=0.1,
            mtp_num_heads=3,
            mtp_loss_weight=0.3,
        ),
        "V6_ZeroStatic_BitNet": _base_v6(
            "V6_ZeroStatic_BitNet",
            use_bitlinear=True,
            use_static_prior=False,
            use_prior_residual=False,
            ood_gate_source="neural",
            ood_gate_threshold=0.8,
            ood_gate_slope=2.5,
            ood_neural_damp=0.55,
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=4,
            reasoning_loops=2,
            loop_aux_loss_weight=0.1,
            mtp_num_heads=3,
            mtp_loss_weight=0.3,
        ),
        # --- Track 1: Pure Neural Hard Reasoning Suite (Zero Priors, Exact Parameter Match) ---
        "V6_Pure_Base_R1_BF16": _pure_v6("V6_Pure_Base_R1_BF16", use_mhc=False, reasoning_loops=1),
        "V6_Pure_mHC_R1_BF16": _pure_v6("V6_Pure_mHC_R1_BF16", use_mhc=True, mhc_streams=4, reasoning_loops=1),
        "V6_Pure_LoopOnly_R2_BF16": _pure_v6(
            "V6_Pure_LoopOnly_R2_BF16", use_mhc=False, reasoning_loops=2, loop_aux_loss_weight=0.3
        ),
        "V6_Pure_Reasoner_R2_BF16": _pure_v6(
            "V6_Pure_Reasoner_R2_BF16", use_mhc=True, mhc_streams=4, reasoning_loops=2, loop_aux_loss_weight=0.3
        ),
        "V6_Pure_Reasoner_R2_BitNet": _pure_v6(
            "V6_Pure_Reasoner_R2_BitNet",
            use_bitlinear=True,
            use_mhc=True,
            mhc_streams=4,
            reasoning_loops=2,
            loop_aux_loss_weight=0.1,
        ),
    }


def get_ablation_configs(scale: str = "base") -> Dict[str, ModelConfig]:
    """Return all V1-V4 matched-parameter configs at scale in {small, small6, base, large}."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_PRESETS.keys())}")
    sp = SCALE_PRESETS[scale]
    dm, dl, nl, nh, hl = sp["d_model"], sp["d_local"], sp["n_layers"], sp["n_heads"], sp["hier_layers"]

    cfgs = {
        "B0_Transformer": ModelConfig(
            name="B0_Transformer",
            backbone_type="transformer",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
            ffn_mult=2.84,
        ),
        "B1_LinearSSM": ModelConfig(
            name="B1_LinearSSM",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "F0_EPBitNet": ModelConfig(
            name="F0_EPBitNet",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="entropy",
            max_chunk_len=8,
            use_prior_residual=True,
            use_entropy_film=True,
            d_model=dm,
            d_local=dl,
            n_layers=hl,
            n_heads=nh,
            local_enc_layers=2,
            local_dec_layers=2,
        ),
        "A1_wo_Prior": ModelConfig(
            name="A1_wo_Prior",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="entropy",
            max_chunk_len=8,
            use_prior_residual=False,
            use_entropy_film=False,
            d_model=dm,
            d_local=dl,
            n_layers=hl,
            n_heads=nh,
            local_enc_layers=2,
            local_dec_layers=2,
        ),
        "A2_wo_EntropyFiLM": ModelConfig(
            name="A2_wo_EntropyFiLM",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="entropy",
            max_chunk_len=8,
            use_prior_residual=True,
            use_entropy_film=False,
            d_model=dm,
            d_local=dl,
            n_layers=hl,
            n_heads=nh,
            local_enc_layers=2,
            local_dec_layers=2,
        ),
        "A3_FixedChunk": ModelConfig(
            name="A3_FixedChunk",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="fixed",
            fixed_stride=4,
            max_chunk_len=8,
            use_prior_residual=True,
            use_entropy_film=True,
            d_model=dm,
            d_local=dl,
            n_layers=hl,
            n_heads=nh,
            local_enc_layers=2,
            local_dec_layers=2,
        ),
        "A4_wo_BitLinear": ModelConfig(
            name="A4_wo_BitLinear",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            chunk_mode="entropy",
            max_chunk_len=8,
            use_prior_residual=True,
            use_entropy_film=True,
            d_model=dm,
            d_local=dl,
            n_layers=hl,
            n_heads=nh,
            local_enc_layers=2,
            local_dec_layers=2,
        ),
        "V2A_FlatEPBitNet": ModelConfig(
            name="V2A_FlatEPBitNet",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="none",
            use_prior_residual=True,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V2B_EntropyMoD": ModelConfig(
            name="V2B_EntropyMoD",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="none",
            use_prior_residual=True,
            use_entropy_film=True,
            use_entropy_mod=True,
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V2C_FlatEP_BF16": ModelConfig(
            name="V2C_FlatEP_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=True,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V2D_EntropyMoD_BF16": ModelConfig(
            name="V2D_EntropyMoD_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=True,
            use_entropy_film=True,
            use_entropy_mod=True,
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V3A_NoCrutch_BitNet": ModelConfig(
            name="V3A_NoCrutch_BitNet",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="none",
            use_prior_residual=False,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V3B_EntropyMoD_NoCrutch": ModelConfig(
            name="V3B_EntropyMoD_NoCrutch",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="none",
            use_prior_residual=False,
            use_entropy_film=True,
            use_entropy_mod=True,
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V3C_PriorDropAux_BitNet": ModelConfig(
            name="V3C_PriorDropAux_BitNet",
            backbone_type="linear_ssm",
            use_bitlinear=True,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V3D_PriorDropAux_BF16": ModelConfig(
            name="V3D_PriorDropAux_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=True,
            mod_threshold=0.0,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
        "V3E_FlatPriorDropAux_BF16": ModelConfig(
            name="V3E_FlatPriorDropAux_BF16",
            backbone_type="linear_ssm",
            use_bitlinear=False,
            chunk_mode="none",
            use_prior_residual=True,
            prior_dropout=0.5,
            aux_neural_loss_weight=0.5,
            prior_gate_init_bias=-2.0,
            use_entropy_film=True,
            use_entropy_mod=False,
            d_model=dm,
            n_layers=nl,
            n_heads=nh,
        ),
    }
    cfgs.update(get_v4_configs(scale))
    cfgs.update(get_v5_configs(scale))
    cfgs.update(get_v51_configs(scale))
    cfgs.update(get_v6_configs(scale))
    return cfgs


class LocalByteBlock(nn.Module):
    """Lightweight strictly causal byte-level block (depthwise conv + FFN)."""

    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        use_bitlinear: bool = False,
        use_entropy_film: bool = False,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.conv = CausalDepthwiseConv1d(dim, kernel_size=kernel_size)
        self.conv_proj = make_linear(dim, dim, use_bitlinear=use_bitlinear, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_hidden, use_bitlinear=use_bitlinear)
        self.film = EntropyFiLM(dim) if use_entropy_film else None

    def forward(self, x: torch.Tensor, e_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        if self.film is not None and e_feat is not None:
            h = self.film(h, e_feat)
        x = x + self.conv_proj(F.silu(self.conv(h)))
        x = x + self.ffn(self.norm2(x))
        return x


class EPBitNetModel(nn.Module):
    """Unified byte-level language model covering all V1-V4 variants + O(1) forward_step()."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.is_hierarchical = cfg.chunk_mode in ("entropy", "fixed")

        emb_dim = cfg.d_local if self.is_hierarchical else cfg.d_model
        self.byte_emb = nn.Embedding(cfg.vocab_size, emb_dim)

        self.episodic_prior = (
            OnlineEpisodicPrior(
                window=cfg.episodic_window,
                decay=cfg.episodic_decay,
                fix_entropy=cfg.fix_episodic_entropy,
                long_window=cfg.episodic_long_window,
                long_decay=cfg.episodic_long_decay,
                long_order3=cfg.episodic_long_order3,
            )
            if cfg.use_episodic_prior
            else None
        )
        self.has_static_signal = self.needs_prior()
        self.has_episodic_signal = bool(cfg.use_episodic_prior)
        if self.has_static_signal and self.has_episodic_signal:
            self.base_ent_dim = 6
        else:
            self.base_ent_dim = 3

        if cfg.use_entropy_film:
            self.ent_in_proj = nn.Linear(self.base_ent_dim, emb_dim)
            nn.init.zeros_(self.ent_in_proj.weight)
            nn.init.zeros_(self.ent_in_proj.bias)
        else:
            self.ent_in_proj = None

        if self.is_hierarchical:
            local_ffn = cfg.ffn_hidden(cfg.d_local)
            self.local_encoder = nn.ModuleList(
                [
                    LocalByteBlock(
                        cfg.d_local,
                        local_ffn,
                        use_bitlinear=cfg.use_bitlinear,
                        use_entropy_film=cfg.use_entropy_film,
                        kernel_size=5,
                    )
                    for _ in range(cfg.local_enc_layers)
                ]
            )
            self.patcher = CausalPatcher(
                d_local=cfg.d_local,
                d_model=cfg.d_model,
                max_chunk_len=cfg.max_chunk_len,
                use_bitlinear=cfg.use_bitlinear,
            )
            self.dec_fuse = make_linear(
                cfg.d_local * 2, cfg.d_local, use_bitlinear=cfg.use_bitlinear, bias=False
            )
            self.local_decoder = nn.ModuleList(
                [
                    LocalByteBlock(
                        cfg.d_local,
                        local_ffn,
                        use_bitlinear=cfg.use_bitlinear,
                        use_entropy_film=cfg.use_entropy_film,
                        kernel_size=5,
                    )
                    for _ in range(cfg.local_dec_layers)
                ]
            )
        else:
            self.local_encoder = None
            self.patcher = None
            self.dec_fuse = None
            self.local_decoder = None

        main_ffn = cfg.ffn_hidden(cfg.d_model)
        self.mid_ent_dim = (self.base_ent_dim + 1) if (cfg.use_entropy_mod and cfg.use_mod_delta_t) else self.base_ent_dim
        blocks = []
        for idx in range(cfg.n_layers):
            is_mid_mod = cfg.use_entropy_mod and (0 < idx < cfg.n_layers - 1)
            blk_ent_dim = self.mid_ent_dim if is_mid_mod else self.base_ent_dim
            if cfg.backbone_type == "transformer":
                blocks.append(
                    TransformerBlock(
                        dim=cfg.d_model,
                        n_heads=cfg.n_heads,
                        ffn_hidden=main_ffn,
                        max_seq_len=cfg.max_seq_len,
                        use_entropy_film=cfg.use_entropy_film,
                        ent_dim=blk_ent_dim,
                        use_short_conv=cfg.use_short_conv,
                    )
                )
            elif cfg.backbone_type == "linear_ssm":
                blocks.append(
                    LinearSSMBlock(
                        dim=cfg.d_model,
                        n_heads=cfg.n_heads,
                        ffn_hidden=main_ffn,
                        use_bitlinear=cfg.use_bitlinear,
                        use_entropy_film=cfg.use_entropy_film,
                        ent_dim=blk_ent_dim,
                        chunk_size=cfg.chunk_attn_size,
                        single_norm=cfg.single_norm,
                    )
                )
            elif cfg.backbone_type == "delta_ssm":
                blocks.append(
                    SurpriseGatedDeltaBlock(
                        dim=cfg.d_model,
                        n_heads=cfg.n_heads,
                        ffn_hidden=main_ffn,
                        use_bitlinear=cfg.use_bitlinear,
                        use_entropy_film=cfg.use_entropy_film,
                        ent_dim=blk_ent_dim,
                        chunk_size=cfg.delta_chunk_size,
                        single_norm=cfg.single_norm,
                    )
                )
            else:
                raise ValueError(f"Unknown backbone_type: {cfg.backbone_type}")
        self.blocks = nn.ModuleList(blocks)

        out_dim = cfg.d_local if self.is_hierarchical else cfg.d_model
        self.final_norm = RMSNorm(out_dim)
        self.lm_head = nn.Linear(out_dim, cfg.vocab_size, bias=False)

        # V6 Module A: Surprise-Modulated Manifold-Constrained Hyper-Connections (mHC)
        self.use_mhc = bool(cfg.use_mhc)
        if self.use_mhc:
            assert not self.is_hierarchical and not cfg.use_entropy_mod, (
                "V6 SurpriseManifoldHC requires flat (non-hierarchical, non-MoD) backbone"
            )
            self.mhc_layers = nn.ModuleList(
                [
                    SurpriseManifoldHC(
                        dim=cfg.d_model,
                        n_streams=cfg.mhc_streams,
                        ent_dim=self.base_ent_dim,
                        sinkhorn_iters=cfg.mhc_sinkhorn_iters,
                    )
                    for _ in range(cfg.n_layers)
                ]
            )
            out_w = torch.full((cfg.mhc_streams,), -1.0)
            out_w[0] = 1.5
            out_w[cfg.mhc_streams - 1] = -0.5
            self.mhc_out_logits = nn.Parameter(out_w)
        else:
            self.mhc_layers = None
            self.mhc_out_logits = None

        # V6 Module B: Shared-Weight Recurrent Latent Reasoning Loops (Zero Extra BitLinear Weights)
        self.reasoning_loops = int(max(1, cfg.reasoning_loops))
        if self.reasoning_loops > 1:
            assert not self.is_hierarchical and not cfg.use_entropy_mod, (
                "V6 recurrent reasoning_loops requires flat (non-hierarchical, non-MoD) backbone"
            )
            self.loop_embs = nn.Parameter(torch.zeros(self.reasoning_loops, cfg.d_model))
            nn.init.normal_(self.loop_embs, std=0.01)
            # Independent readout norms for intermediate loops r = 0 .. R-2; final loop uses self.final_norm
            self.loop_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.reasoning_loops - 1)])
            self.feedback_bridge = TopDownFeedbackBridge(
                dim=cfg.d_model,
                n_streams=cfg.mhc_streams if self.use_mhc else 1,
                ent_dim=self.base_ent_dim,
            )
        else:
            self.loop_embs = None
            self.loop_norms = None
            self.feedback_bridge = None

        # V6 Module C: Lightweight Sequential Byte-MTP (t+2..t+1+M, shares byte_emb & lm_head)
        if cfg.mtp_num_heads > 0:
            self.mtp = SequentialByteMTP(dim=out_dim, num_heads=cfg.mtp_num_heads, hidden_mult=0.5)
        else:
            self.mtp = None

        if cfg.use_prior_residual:
            self.prior_gate = nn.Sequential(
                nn.Linear(out_dim + self.base_ent_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.prior_gate[-1].weight)
            nn.init.constant_(self.prior_gate[-1].bias, cfg.prior_gate_init_bias)
        else:
            self.prior_gate = None

        if cfg.use_episodic_residual:
            assert cfg.use_episodic_prior, "use_episodic_residual requires use_episodic_prior=True"
            self.episodic_gate = nn.Sequential(
                nn.Linear(out_dim + self.base_ent_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.episodic_gate[-1].weight)
            nn.init.constant_(self.episodic_gate[-1].bias, cfg.episodic_gate_init_bias)
        else:
            self.episodic_gate = None

        if cfg.use_entropy_mod:
            assert not self.is_hierarchical and cfg.n_layers >= 3, (
                "Entropy-MoD requires flat backbone with n_layers >= 3"
            )
            self.mod_gate = nn.Sequential(
                nn.Linear(cfg.d_model + self.mid_ent_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.mod_gate[-1].weight)
            nn.init.zeros_(self.mod_gate[-1].bias)
        else:
            self.mod_gate = None

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.byte_emb.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    @staticmethod
    def _causal_ema(d: torch.Tensor, rho: float) -> torch.Tensor:
        """Exact vectorized strictly-causal EMA: ema_t = rho * ema_{t-1} + (1 - rho) * d_t, ema_{-1} = 0."""
        T = d.size(1)
        idx = torch.arange(T, device=d.device, dtype=torch.int64)
        dt = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T): t - s
        tril = dt >= 0
        dt_safe = dt.clamp(min=0).float()
        w = torch.where(
            tril,
            (1.0 - rho) * torch.pow(torch.tensor(rho, device=d.device, dtype=torch.float32), dt_safe),
            torch.zeros((T, T), device=d.device, dtype=torch.float32),
        )
        return torch.matmul(d.float(), w.transpose(0, 1))

    def needs_prior(self) -> bool:
        """Whether this model requires an external offline static statistical prior."""
        if not self.cfg.use_static_prior:
            return False
        return (
            self.cfg.chunk_mode == "entropy"
            or self.cfg.use_prior_residual
            or self.cfg.use_entropy_film
            or (self.cfg.use_entropy_mod and self.cfg.mod_routing_mode == "entropy")
        )

    def _sample_random_mod_mask(self, B: int, T: int, device: torch.device, x: torch.Tensor) -> torch.Tensor:
        """Strictly causal random routing mask for V4_RandomMoD_BF16 control.

        During training: independent i.i.d. Bernoulli(random_mod_rate) per byte.
        During eval: deterministic per-byte hash of position t only (100% reproducible, strictly causal!).
        """
        if self.training:
            active = torch.rand((B, T), device=device) < self.cfg.random_mod_rate
        else:
            # Deterministic position-only hash in [0, 1) (strictly causal: zero dependence on x_{>t})
            pos = torch.arange(T, device=device, dtype=torch.int64)
            hashed = ((pos * 2654435761) ^ (pos >> 16)) & 0xFFFF
            u = hashed.float() / 65536.0
            active = (u < self.cfg.random_mod_rate).unsqueeze(0).expand(B, T).clone()
        active[:, 0] = True
        return active

    def _readout_mhc(self, X: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.mhc_out_logits.float(), dim=-1).to(X.dtype)
        return torch.matmul(w, X)

    def _loop_readout_norm(self, h: torch.Tensor, loop_idx: int) -> torch.Tensor:
        if self.loop_norms is not None and loop_idx < len(self.loop_norms):
            return self.loop_norms[loop_idx](h)
        return self.final_norm(h)

    def forward(
        self,
        x: torch.Tensor,
        prior=None,
        targets: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        early_exit_thr: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass returning logits (B, T, 256) and diagnostic stats."""
        B, T = x.shape
        stats: Dict[str, float] = {
            "avg_patch_len": 1.0,
            "prior_gate_mean": 0.0,
            "episodic_gate_mean": 0.0,
            "ood_tau_mean": 0.0,
            "active_compute_ratio": 1.0,
            "padded_compute_ratio": 1.0,
            "early_exit_rate": 0.0,
        }
        self._last_neural_logits: Optional[torch.Tensor] = None
        self._last_loop_logits = []
        self._last_mtp_logits = []

        log_p_next: Optional[torch.Tensor] = None
        log_p_epi: Optional[torch.Tensor] = None
        e_stat: Optional[torch.Tensor] = None
        e_epi: Optional[torch.Tensor] = None
        e_feat: Optional[torch.Tensor] = None
        surprise_stat: Optional[torch.Tensor] = None
        surprise_epi: Optional[torch.Tensor] = None
        surprise_curr: Optional[torch.Tensor] = None

        if self.has_static_signal:
            assert prior is not None, f"Model {self.cfg.name} requires a static statistical prior!"
            log_p_next, entropy_next, surprise_stat = prior(x)
            e_stat = prior.normalized_entropy_features(entropy_next, surprise_stat)
            surprise_curr = surprise_stat

        if self.episodic_prior is not None:
            log_p_epi, epi_ent, surprise_epi = self.episodic_prior(x)
            e_epi = self.episodic_prior.normalized_entropy_features(epi_ent, surprise_epi)
            if surprise_curr is None:
                surprise_curr = surprise_epi

        if e_stat is not None and e_epi is not None:
            novelty_gap = e_stat[..., 0] - e_epi[..., 0]
            e_feat = torch.cat([e_stat, e_epi[..., :2], novelty_gap.unsqueeze(-1)], dim=-1)
        elif e_stat is not None:
            e_feat = e_stat
        elif e_epi is not None:
            e_feat = e_epi

        h = self.byte_emb(x)
        if self.ent_in_proj is not None and e_feat is not None:
            h = h + self.ent_in_proj(e_feat.to(h.dtype))

        if self.is_hierarchical:
            for blk in self.local_encoder:
                h = blk(h, e_feat=e_feat if self.cfg.use_entropy_film else None)

            if self.cfg.chunk_mode == "entropy":
                boundary = compute_entropy_boundaries(
                    surprise_curr,
                    threshold=prior.surprise_threshold,
                    max_chunk_len=self.cfg.max_chunk_len,
                )
            else:
                boundary = compute_fixed_boundaries(
                    B, T, stride=self.cfg.fixed_stride, device=x.device
                )

            dummy_e = e_feat if e_feat is not None else torch.zeros(B, T, 3, device=x.device, dtype=h.dtype)
            z, patch_e, meta = self.patcher.pack(h, dummy_e, boundary)
            stats["avg_patch_len"] = meta.avg_patch_len
            # Honest FLOP-weighted compute ratio accounting for local enc/dec + main backbone
            local_w = float((self.cfg.local_enc_layers + self.cfg.local_dec_layers) * (self.cfg.d_local ** 2))
            main_w = float(self.cfg.n_layers * (self.cfg.d_model ** 2))
            stats["active_compute_ratio"] = (local_w + main_w / max(meta.avg_patch_len, 1.0)) / (local_w + main_w)
            stats["padded_compute_ratio"] = (local_w + main_w * (z.size(1) / float(T))) / (local_w + main_w)

            for blk in self.blocks:
                z = blk(z, e_feat=patch_e if self.cfg.use_entropy_film else None)

            patch_ctx = self.patcher.unpack_causal(z, meta)
            h = h + self.dec_fuse(torch.cat([h, patch_ctx], dim=-1))
            for blk in self.local_decoder:
                h = blk(h, e_feat=e_feat if self.cfg.use_entropy_film else None)
        elif self.cfg.use_entropy_mod:
            film_e = e_feat if self.cfg.use_entropy_film else None
            h = self.blocks[0](h, e_feat=film_e)

            if self.cfg.mod_routing_mode == "random":
                active = self._sample_random_mod_mask(B, T, h.device, x)
            else:
                assert e_feat is not None
                difficulty = 0.5 * e_feat[..., 0] + 0.5 * e_feat[..., 1]
                active = difficulty > self.cfg.mod_threshold
                active[:, 0] = True

            pos_in_sub = torch.cumsum(active.to(torch.int64), dim=1) - 1
            n_active_per_row = active.sum(dim=1)
            M_act = int(n_active_per_row.max().item())

            D = h.size(-1)
            active_f = active.unsqueeze(-1).to(h.dtype)
            idx_d = pos_in_sub.unsqueeze(-1).expand(B, T, D)
            x_sub = torch.zeros(B, M_act, D, device=h.device, dtype=h.dtype)
            x_sub.scatter_add_(1, idx_d, h * active_f)

            if e_feat is not None:
                E_dim = e_feat.size(-1)
                idx_e = pos_in_sub.unsqueeze(-1).expand(B, T, E_dim)
                e_sub = torch.zeros(B, M_act, E_dim, device=h.device, dtype=e_feat.dtype)
                e_sub.scatter_add_(1, idx_e, e_feat * active.unsqueeze(-1).to(e_feat.dtype))
            else:
                e_sub = torch.zeros(B, M_act, 3, device=h.device, dtype=torch.float32)

            valid_sub = torch.arange(M_act, device=h.device).unsqueeze(0) < n_active_per_row.unsqueeze(1)

            # V4: Exact strictly-causal step gap delta_t_k = t_k - t_{k-1} across skipped bytes
            delta_t_sub: Optional[torch.Tensor] = None
            e_mid = e_sub
            if self.cfg.use_mod_delta_t:
                t_grid = torch.arange(T, device=h.device, dtype=torch.float32).unsqueeze(0).expand(B, T)
                t_sub = torch.zeros(B, M_act, device=h.device, dtype=torch.float32)
                t_sub.scatter_add_(1, pos_in_sub, t_grid * active.float())
                delta_t_sub = torch.ones_like(t_sub)
                if M_act > 1:
                    delta_t_sub[:, 1:] = (t_sub[:, 1:] - t_sub[:, :-1]).clamp(min=1.0)
                delta_t_sub = torch.where(valid_sub, delta_t_sub, torch.ones_like(delta_t_sub))
                log_dt = torch.log(delta_t_sub).unsqueeze(-1)  # >= 0.0
                e_mid = torch.cat([e_sub, log_dt.to(e_sub.dtype)], dim=-1)

            z_sub = x_sub
            for blk in self.blocks[1:-1]:
                z_sub = blk(
                    z_sub,
                    e_feat=e_mid if self.cfg.use_entropy_film else None,
                    valid_mask=valid_sub,
                    delta_t=delta_t_sub,
                )

            gate_in = torch.cat([z_sub, e_mid.to(z_sub.dtype)], dim=-1)
            r_w = 2.0 * torch.sigmoid(self.mod_gate(gate_in))
            delta_sub = (z_sub - x_sub) * r_w

            delta_full = torch.gather(delta_sub, 1, idx_d)
            h = h + delta_full * active_f

            h = self.blocks[-1](h, e_feat=film_e)

            mid_ratio = float(active.float().mean().item())
            padded_ratio = float(M_act) / float(T)
            n_mid = len(self.blocks) - 2
            stats["active_compute_ratio"] = (2.0 + n_mid * mid_ratio) / float(len(self.blocks))
            stats["padded_compute_ratio"] = (2.0 + n_mid * padded_ratio) / float(len(self.blocks))
        else:
            R_eff = int(num_loops) if num_loops is not None else self.reasoning_loops
            if R_eff > 1 and self.feedback_bridge is None:
                raise ValueError("num_loops > 1 requires a model initialized with reasoning_loops > 1")
            ee_thr = (
                early_exit_thr
                if early_exit_thr is not None
                else (self.cfg.loop_early_exit_thr if (not self.training and self.cfg.loop_early_exit_thr >= 0.0) else None)
            )
            film_e = e_feat if self.cfg.use_entropy_film else None

            if R_eff == 1 and not self.use_mhc:
                for blk in self.blocks:
                    h = blk(h, e_feat=film_e)
                h = self._loop_readout_norm(h, 0)
            else:
                h_anchor = h
                X = h_anchor.unsqueeze(-2).repeat(1, 1, self.cfg.mhc_streams, 1) if self.use_mhc else None
                h_loop_out = h_anchor
                h_r0_norm: Optional[torch.Tensor] = None

                for r in range(R_eff):
                    le = (
                        self.loop_embs[min(r, self.loop_embs.size(0) - 1)]
                        if self.loop_embs is not None
                        else None
                    )
                    if r == 0:
                        if self.use_mhc:
                            if le is not None:
                                X = X + le.to(X.dtype)
                        else:
                            if le is not None:
                                h = h + le.to(h.dtype)
                    else:
                        if self.use_mhc:
                            X = self.feedback_bridge.forward_streams(h_anchor, X, h_loop_out, e_feat=e_feat)
                            if le is not None:
                                X = X + le.to(X.dtype)
                        else:
                            h = self.feedback_bridge.forward_single(h_anchor, h_loop_out, e_feat=e_feat)
                            if le is not None:
                                h = h + le.to(h.dtype)

                    for idx, blk in enumerate(self.blocks):
                        if self.use_mhc:
                            h_in, gates = self.mhc_layers[idx].read_in(X, e_feat=e_feat)
                            h_out = blk(h_in, e_feat=film_e)
                            X = self.mhc_layers[idx].write_out(X, h_out - h_in, gates)
                        else:
                            h = blk(h, e_feat=film_e)

                    h_loop_out = self._readout_mhc(X) if self.use_mhc else h
                    if r < R_eff - 1:
                        if r == 0 and ee_thr is not None and e_feat is not None:
                            h_r0_norm = self._loop_readout_norm(h_loop_out, 0)
                        if self.training and self.cfg.loop_aux_loss_weight > 0.0:
                            h_mid_n = self._loop_readout_norm(h_loop_out, r)
                            self._last_loop_logits.append(self.lm_head(h_mid_n))

                h = self._loop_readout_norm(h_loop_out, R_eff - 1)
                if ee_thr is not None and R_eff > 1 and h_r0_norm is not None and e_feat is not None:
                    difficulty = 0.5 * e_feat[..., 0] + 0.5 * e_feat[..., 1]
                    need_deep = difficulty > ee_thr
                    need_deep[:, 0] = True
                    h = torch.where(need_deep.unsqueeze(-1), h, h_r0_norm)
                    active_loop_frac = float(need_deep.float().mean().item())
                    stats["active_compute_ratio"] = (1.0 + (R_eff - 1) * active_loop_frac) / float(R_eff)
                    stats["padded_compute_ratio"] = stats["active_compute_ratio"]
                    stats["early_exit_rate"] = 1.0 - active_loop_frac

        if self.is_hierarchical or self.cfg.use_entropy_mod:
            h = self.final_norm(h)
        neural_logits = self.lm_head(h)
        logits = neural_logits

        if (
            self.mtp is not None
            and targets is not None
            and self.training
            and self.cfg.mtp_loss_weight > 0.0
        ):
            self._last_mtp_logits = self.mtp.forward_train(h, targets, self.byte_emb, self.lm_head)

        used_any_prior_residual = False
        ood_tau: Optional[torch.Tensor] = None
        if (
            self.cfg.use_ood_adaptive_gate
            and surprise_epi is not None
            and self.episodic_gate is not None
        ):
            src = self.cfg.ood_gate_source
            surp_ref: Optional[torch.Tensor] = None
            if src == "static" or (src == "auto" and surprise_stat is not None):
                surp_ref = surprise_stat
            elif src == "neural" or (src == "auto" and surprise_stat is None):
                # Strictly causal neural surprise: S_neural(x_t) = -log2 P_neural(x_t | x_{<t})
                with torch.no_grad():
                    surp_neural = torch.full((B, T), 8.0, device=x.device, dtype=torch.float32)
                    if T > 1:
                        prev_nlp = F.log_softmax(neural_logits[:, :-1, :].detach().float(), dim=-1)
                        cur_nlp = prev_nlp.gather(2, x[:, 1:].long().unsqueeze(-1)).squeeze(-1)
                        surp_neural[:, 1:] = (-cur_nlp / LN2).clamp(min=0.0, max=20.0)
                surp_ref = surp_neural

            if surp_ref is not None:
                # Strictly causal EMA of (S_ref - S_epi): negative in-domain, positive OOD
                ema_d = self._causal_ema(surp_ref - surprise_epi, self.cfg.ood_ema_rho)
                ood_tau = torch.sigmoid(self.cfg.ood_gate_slope * (ema_d - self.cfg.ood_gate_threshold)).unsqueeze(-1)
                stats["ood_tau_mean"] = float(ood_tau.detach().mean().item())

        if ood_tau is not None:
            # Asymmetric OOD-Calibrated Tri-System Log-Opinion Pool:
            # - In-domain (tau ~ 0): reduces exactly to V5 Anti-Shadowing (zero interference!)
            # - Extreme OOD (tau -> 1): suppresses poisoned static prior, cools English neural logits,
            #   and ramps OnlineEpisodicPrior weight cleanly toward 1.0!
            base_neural_lp = F.log_softmax(neural_logits.float(), dim=-1).to(logits.dtype)
            tau_cast = ood_tau.to(logits.dtype)
            drop_epi_mask = None
            if self.training and self.cfg.episodic_dropout > 0.0:
                keep_prob = 1.0 - self.cfg.episodic_dropout
                drop_epi_mask = (
                    torch.rand((B, T, 1), device=logits.device, dtype=logits.dtype) < keep_prob
                ).to(logits.dtype)
                tau_eff = tau_cast * drop_epi_mask
            else:
                tau_eff = tau_cast

            logits = (1.0 - self.cfg.ood_neural_damp * tau_eff) * base_neural_lp

            if self.prior_gate is not None and log_p_next is not None and e_feat is not None:
                gate_in = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in))
                lam_ood = lam * (1.0 - tau_eff)
                if self.training and self.cfg.prior_dropout > 0.0:
                    keep_p = 1.0 - self.cfg.prior_dropout
                    d_mask = (torch.rand((B, T, 1), device=logits.device, dtype=logits.dtype) < keep_p).to(logits.dtype)
                    lam_eff = lam_ood * d_mask
                else:
                    lam_eff = lam_ood
                logits = logits + lam_eff * log_p_next.to(logits.dtype)
                stats["prior_gate_mean"] = float(lam_ood.detach().mean().item())
                used_any_prior_residual = True

            if self.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
                gate_in_epi = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(self.episodic_gate(gate_in_epi))
                lam_epi_ood = lam_epi + tau_eff * (1.0 - lam_epi).clamp(min=0.0)
                if drop_epi_mask is not None:
                    lam_epi_eff = lam_epi_ood * drop_epi_mask
                else:
                    lam_epi_eff = lam_epi_ood
                logits = logits + lam_epi_eff * log_p_epi.to(logits.dtype)
                stats["episodic_gate_mean"] = float(lam_epi_ood.detach().mean().item())
                used_any_prior_residual = True
        else:
            if self.prior_gate is not None and log_p_next is not None and e_feat is not None:
                gate_in = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in))
                if self.training and self.cfg.prior_dropout > 0.0:
                    keep_prob = 1.0 - self.cfg.prior_dropout
                    drop_mask = (
                        torch.rand((B, T, 1), device=logits.device, dtype=logits.dtype) < keep_prob
                    ).to(logits.dtype)
                    lam_eff = lam * drop_mask
                else:
                    lam_eff = lam
                logits = logits + (lam_eff * log_p_next.to(logits.dtype))
                stats["prior_gate_mean"] = float(lam.detach().mean().item())
                used_any_prior_residual = True

            if self.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
                gate_in_epi = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(self.episodic_gate(gate_in_epi))
                if self.training and self.cfg.episodic_dropout > 0.0:
                    keep_prob = 1.0 - self.cfg.episodic_dropout
                    drop_mask = (
                        torch.rand((B, T, 1), device=logits.device, dtype=logits.dtype) < keep_prob
                    ).to(logits.dtype)
                    lam_epi_eff = lam_epi * drop_mask
                else:
                    lam_epi_eff = lam_epi
                logits = logits + (lam_epi_eff * log_p_epi.to(logits.dtype))
                stats["episodic_gate_mean"] = float(lam_epi.detach().mean().item())
                used_any_prior_residual = True

        if used_any_prior_residual and self.training and self.cfg.aux_neural_loss_weight > 0.0:
            self._last_neural_logits = neural_logits

        return logits, stats

    # -----------------------------------------------------------------------
    # V4: True O(1) Streaming Autoregressive Inference (supports MoD skip & KV-Cache)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def init_inference_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        prior=None,
        num_loops: Optional[int] = None,
    ) -> dict:
        assert not self.is_hierarchical, "forward_step supports flat & Entropy-MoD models (V2-V6)."
        R_eff = int(num_loops) if num_loops is not None else self.reasoning_loops
        st = {
            "prior_state": prior.init_step_state(batch_size, device) if (self.has_static_signal and prior is not None) else None,
            "episodic_state": self.episodic_prior.init_step_state(batch_size, device) if self.episodic_prior is not None else None,
            "block_states": [blk.init_state(batch_size, device, dtype) for blk in self.blocks],
            "ood_ema_d": torch.zeros((batch_size,), dtype=torch.float32, device=device),
            "prev_neural_lp": torch.full((batch_size, self.cfg.vocab_size), -math.log(float(self.cfg.vocab_size)), dtype=torch.float32, device=device),
            "step_idx": 0,
            "last_active_t": torch.zeros((batch_size,), dtype=torch.int64, device=device),
            "active_count": 0,
            "num_loops": R_eff,
            "last_h_final": None,
        }
        if R_eff > 1:
            st["loop_block_states"] = [
                [blk.init_state(batch_size, device, dtype) for blk in self.blocks]
                for _ in range(R_eff)
            ]
        return st

    @torch.no_grad()
    def forward_step(
        self,
        x_t: torch.Tensor,  # (B,) int64
        state: dict,
        prior=None,
        num_loops: Optional[int] = None,
        early_exit_thr: Optional[float] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Process ONE byte in O(1) state memory (Linear/Delta-SSM) or O(N) KV-cache (Transformer).

        Supports V4 Causal Entropy-MoD, V5/V5.1 Dual-Scale Hippocampus + OOD Gate,
        and V6 mHC + Shared-Weight Recurrent Reasoning Loops (exact match to parallel forward()).
        Returns logits (B, 256) and updated state.
        """
        B = x_t.size(0)
        device = x_t.device
        step_idx = int(state["step_idx"])

        log_p_next: Optional[torch.Tensor] = None
        log_p_epi: Optional[torch.Tensor] = None
        surp_stat: Optional[torch.Tensor] = None
        surp_epi: Optional[torch.Tensor] = None
        e_stat: Optional[torch.Tensor] = None
        e_epi: Optional[torch.Tensor] = None
        e_feat: Optional[torch.Tensor] = None
        if self.has_static_signal:
            assert prior is not None
            log_p_next, _, surp_stat, e_stat = prior.step(x_t, state["prior_state"])
        if self.episodic_prior is not None:
            log_p_epi, _, surp_epi, e_epi = self.episodic_prior.step(x_t, state["episodic_state"])

        if e_stat is not None and e_epi is not None:
            novelty_gap = e_stat[:, 0] - e_epi[:, 0]
            e_feat = torch.cat([e_stat, e_epi[:, :2], novelty_gap.unsqueeze(-1)], dim=-1)
        elif e_stat is not None:
            e_feat = e_stat
        elif e_epi is not None:
            e_feat = e_epi

        h = self.byte_emb(x_t)
        if self.ent_in_proj is not None and e_feat is not None:
            h = h + self.ent_in_proj(e_feat.to(h.dtype))

        film_e = e_feat if self.cfg.use_entropy_film else None

        if self.cfg.use_entropy_mod:
            # Dense Layer 0
            h, state["block_states"][0] = self.blocks[0].step(h, state["block_states"][0], e_feat_t=film_e)

            # Strictly causal routing decision
            if step_idx == 0:
                active = torch.ones((B,), dtype=torch.bool, device=device)
            elif self.cfg.mod_routing_mode == "random":
                hashed = ((step_idx * 2654435761) ^ (step_idx >> 16)) & 0xFFFF
                is_act = (float(hashed) / 65536.0) < self.cfg.random_mod_rate
                active = torch.full((B,), is_act, dtype=torch.bool, device=device)
            else:
                assert e_feat is not None
                difficulty = 0.5 * e_feat[:, 0] + 0.5 * e_feat[:, 1]
                active = difficulty > self.cfg.mod_threshold

            if B == 1:
                if bool(active[0].item()):
                    state["active_count"] += 1
                    dt_val = 1.0 if step_idx == 0 else float(step_idx - int(state["last_active_t"][0].item()))
                    state["last_active_t"][0] = step_idx
                    dt_tensor = torch.tensor([dt_val], device=device, dtype=torch.float32) if self.cfg.use_mod_delta_t else None
                    if self.cfg.use_mod_delta_t:
                        e_mid = torch.cat([e_feat, torch.log(dt_tensor).unsqueeze(-1)], dim=-1)
                    else:
                        e_mid = e_feat

                    z = h
                    for i in range(1, len(self.blocks) - 1):
                        z, state["block_states"][i] = self.blocks[i].step(
                            z,
                            state["block_states"][i],
                            e_feat_t=e_mid if self.cfg.use_entropy_film else None,
                            delta_t=dt_tensor,
                        )
                    gate_in = torch.cat([z, e_mid.to(z.dtype)], dim=-1)
                    r_w = 2.0 * torch.sigmoid(self.mod_gate(gate_in))
                    h = h + (z - h) * r_w
            else:
                # General B > 1 masked state update
                if active.any():
                    state["active_count"] += int(active.sum().item())
                    dt_all = torch.ones((B,), device=device, dtype=torch.float32)
                    if step_idx > 0:
                        dt_all = (step_idx - state["last_active_t"]).float().clamp(min=1.0)
                    dt_tensor = dt_all if self.cfg.use_mod_delta_t else None
                    e_mid = (
                        torch.cat([e_feat, torch.log(dt_all).unsqueeze(-1)], dim=-1)
                        if self.cfg.use_mod_delta_t
                        else e_feat
                    )
                    act_f = active.unsqueeze(-1).to(h.dtype)
                    z = h
                    for i in range(1, len(self.blocks) - 1):
                        old_buf = state["block_states"][i]["conv_buf"].clone()
                        old_S = state["block_states"][i]["S"].clone()
                        z, new_st = self.blocks[i].step(
                            z,
                            state["block_states"][i],
                            e_feat_t=e_mid if self.cfg.use_entropy_film else None,
                            delta_t=dt_tensor,
                        )
                        state["block_states"][i]["conv_buf"] = torch.where(active[:, None, None], new_st["conv_buf"], old_buf)
                        state["block_states"][i]["S"] = torch.where(active[:, None, None, None], new_st["S"], old_S)
                    gate_in = torch.cat([z, e_mid.to(z.dtype)], dim=-1)
                    r_w = 2.0 * torch.sigmoid(self.mod_gate(gate_in))
                    h = h + (z - h) * r_w * act_f
                    state["last_active_t"] = torch.where(active, torch.full_like(state["last_active_t"], step_idx), state["last_active_t"])

            # Dense Layer L-1
            h, state["block_states"][-1] = self.blocks[-1].step(h, state["block_states"][-1], e_feat_t=film_e)
            h = self.final_norm(h)
        else:
            R_eff = int(num_loops) if num_loops is not None else int(state.get("num_loops", self.reasoning_loops))
            ee_thr = (
                early_exit_thr
                if early_exit_thr is not None
                else (self.cfg.loop_early_exit_thr if self.cfg.loop_early_exit_thr >= 0.0 else None)
            )
            if R_eff == 1 and not self.use_mhc:
                for i, blk in enumerate(self.blocks):
                    h, state["block_states"][i] = blk.step(h, state["block_states"][i], e_feat_t=film_e)
                h = self._loop_readout_norm(h, 0)
            else:
                if R_eff > 1 and "loop_block_states" not in state:
                    state["loop_block_states"] = [
                        [blk.init_state(B, device, h.dtype) for blk in self.blocks]
                        for _ in range(R_eff)
                    ]
                h_anchor = h
                X = h_anchor.unsqueeze(-2).repeat(1, self.cfg.mhc_streams, 1) if self.use_mhc else None
                h_loop_out = h_anchor
                h_r0_norm: Optional[torch.Tensor] = None

                # For B == 1 streaming early-exit, easy bytes can literally skip Loop 1+!
                skip_deep_b1 = False
                if ee_thr is not None and R_eff > 1 and B == 1 and step_idx > 0 and e_feat is not None:
                    diff_val = float((0.5 * e_feat[0, 0] + 0.5 * e_feat[0, 1]).item())
                    if diff_val <= ee_thr:
                        skip_deep_b1 = True

                loops_to_run = 1 if skip_deep_b1 else R_eff
                for r in range(loops_to_run):
                    blk_states = state["loop_block_states"][r] if R_eff > 1 else state["block_states"]
                    le = (
                        self.loop_embs[min(r, self.loop_embs.size(0) - 1)]
                        if self.loop_embs is not None
                        else None
                    )
                    if r == 0:
                        if self.use_mhc:
                            if le is not None:
                                X = X + le.to(X.dtype)
                        else:
                            if le is not None:
                                h = h + le.to(h.dtype)
                    else:
                        if self.use_mhc:
                            X = self.feedback_bridge.forward_streams(h_anchor, X, h_loop_out, e_feat=e_feat)
                            if le is not None:
                                X = X + le.to(X.dtype)
                        else:
                            h = self.feedback_bridge.forward_single(h_anchor, h_loop_out, e_feat=e_feat)
                            if le is not None:
                                h = h + le.to(h.dtype)

                    for i, blk in enumerate(self.blocks):
                        if self.use_mhc:
                            h_in, gates = self.mhc_layers[i].read_in(X, e_feat=e_feat)
                            h_out, blk_states[i] = blk.step(h_in, blk_states[i], e_feat_t=film_e)
                            X = self.mhc_layers[i].write_out(X, h_out - h_in, gates)
                        else:
                            h, blk_states[i] = blk.step(h, blk_states[i], e_feat_t=film_e)

                    h_loop_out = self._readout_mhc(X) if self.use_mhc else h
                    if r == 0 and ee_thr is not None and R_eff > 1:
                        h_r0_norm = self._loop_readout_norm(h_loop_out, 0)

                if skip_deep_b1:
                    h = h_r0_norm
                else:
                    h = self._loop_readout_norm(h_loop_out, R_eff - 1)
                    if ee_thr is not None and R_eff > 1 and B > 1 and h_r0_norm is not None and e_feat is not None:
                        difficulty = 0.5 * e_feat[:, 0] + 0.5 * e_feat[:, 1]
                        need_deep = difficulty > ee_thr
                        if step_idx == 0:
                            need_deep = torch.ones_like(need_deep)
                        h = torch.where(need_deep.unsqueeze(-1), h, h_r0_norm)

        state["last_h_final"] = h
        neural_logits = self.lm_head(h)
        surp_ref: Optional[torch.Tensor] = None
        if (
            self.cfg.use_ood_adaptive_gate
            and surp_epi is not None
            and self.episodic_gate is not None
        ):
            src = self.cfg.ood_gate_source
            if src == "static" or (src == "auto" and surp_stat is not None):
                surp_ref = surp_stat
            elif src == "neural" or (src == "auto" and surp_stat is None):
                prev_nlp = state.get("prev_neural_lp")
                if prev_nlp is None:
                    prev_nlp = torch.full((B, self.cfg.vocab_size), -math.log(float(self.cfg.vocab_size)), dtype=torch.float32, device=device)
                cur_nlp = prev_nlp.gather(1, x_t.long().unsqueeze(-1)).squeeze(-1)
                surp_ref = (-cur_nlp / LN2).clamp(min=0.0, max=20.0)
                state["prev_neural_lp"] = F.log_softmax(neural_logits.float(), dim=-1)

        if surp_ref is not None:
            rho = self.cfg.ood_ema_rho
            ema_d = rho * state["ood_ema_d"] + (1.0 - rho) * (surp_ref - surp_epi)
            state["ood_ema_d"] = ema_d
            tau = torch.sigmoid(self.cfg.ood_gate_slope * (ema_d - self.cfg.ood_gate_threshold)).unsqueeze(-1).to(neural_logits.dtype)
            base_neural_lp = F.log_softmax(neural_logits.float(), dim=-1).to(neural_logits.dtype)
            logits = (1.0 - self.cfg.ood_neural_damp * tau) * base_neural_lp
            if self.prior_gate is not None and log_p_next is not None and e_feat is not None:
                gate_in = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in)) * (1.0 - tau)
                logits = logits + lam * log_p_next.to(logits.dtype)
            if self.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
                gate_in_epi = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(self.episodic_gate(gate_in_epi))
                lam_epi_ood = lam_epi + tau * (1.0 - lam_epi).clamp(min=0.0)
                logits = logits + lam_epi_ood * log_p_epi.to(logits.dtype)
        else:
            logits = neural_logits
            if self.prior_gate is not None and log_p_next is not None and e_feat is not None:
                gate_in = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in))
                logits = logits + lam * log_p_next.to(logits.dtype)
            if self.episodic_gate is not None and log_p_epi is not None and e_feat is not None:
                gate_in_epi = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(self.episodic_gate(gate_in_epi))
                logits = logits + lam_epi * log_p_epi.to(logits.dtype)

        state["step_idx"] = step_idx + 1
        return logits, state

    @torch.no_grad()
    def forward_verify_chunk(
        self,
        x_chunk: torch.Tensor,  # (B, Kc) int64
        state: dict,
        prior=None,
        num_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """V6 Lossless Speculative Decoding Chunk Verification (1 batched weight pass for Kc draft bytes!).

        Mathematically identical to Kc sequential calls of forward_step(), while amortizing
        BitLinear / BF16 neural weight bandwidth by Kc x! Uses O(1) undo-logging for
        OnlineEpisodicPrior (zero massive 64KB buffer copies).
        Call `commit_verify_chunk(state, verify_ctx, keep_len)` after inspecting `logits_chunk`.
        """
        assert not self.is_hierarchical and not self.cfg.use_entropy_mod
        B, Kc = x_chunk.shape
        device = x_chunk.device
        R_eff = int(num_loops) if num_loops is not None else int(state.get("num_loops", self.reasoning_loops))

        # 1. Advance lightweight priors across Kc steps, recording tiny rollback snapshots/undo logs
        prior_snaps = []
        epi_undos = []
        lp_stat_list = []
        lp_epi_list = []
        surp_stat_list = []
        surp_epi_list = []
        ef_list = []

        p_st = state["prior_state"]
        for j in range(Kc):
            xj = x_chunk[:, j]
            e_stat = e_epi = None
            if self.has_static_signal:
                assert prior is not None
                lp_s, _, ss, e_stat = prior.step(xj, p_st)
                lp_stat_list.append(lp_s)
                surp_stat_list.append(ss)
                prior_snaps.append({
                    "hist": p_st["hist"].clone(),
                    "len": int(p_st["len"]),
                    "prev_row": p_st["prev_row"].clone(),
                    "prev_s_norm": p_st["prev_s_norm"].clone(),
                })
            if self.episodic_prior is not None:
                lp_e, _, se, e_epi, undo = self.episodic_prior.step_with_undo(xj, state["episodic_state"])
                lp_epi_list.append(lp_e)
                surp_epi_list.append(se)
                epi_undos.append(undo)

            if e_stat is not None and e_epi is not None:
                ng = e_stat[:, 0] - e_epi[:, 0]
                ef_list.append(torch.cat([e_stat, e_epi[:, :2], ng.unsqueeze(-1)], dim=-1))
            elif e_stat is not None:
                ef_list.append(e_stat)
            elif e_epi is not None:
                ef_list.append(e_epi)

        log_p_next_c = torch.stack(lp_stat_list, dim=1) if lp_stat_list else None
        log_p_epi_c = torch.stack(lp_epi_list, dim=1) if lp_epi_list else None
        surp_stat_c = torch.stack(surp_stat_list, dim=1) if surp_stat_list else None
        surp_epi_c = torch.stack(surp_epi_list, dim=1) if surp_epi_list else None
        e_feat_c = torch.stack(ef_list, dim=1) if ef_list else None
        film_e_c = e_feat_c if self.cfg.use_entropy_film else None

        # 2. ONE batched neural forward pass across all Kc bytes (amortizes all weight reads!)
        h = self.byte_emb(x_chunk)
        if self.ent_in_proj is not None and e_feat_c is not None:
            h = h + self.ent_in_proj(e_feat_c.to(h.dtype))

        if R_eff > 1 and "loop_block_states" not in state:
            state["loop_block_states"] = [
                [blk.init_state(B, device, h.dtype) for blk in self.blocks]
                for _ in range(R_eff)
            ]

        all_loop_step_states = []  # [r][layer_idx][j] -> block state dict after byte j
        h_anchor = h
        X = h_anchor.unsqueeze(-2).repeat(1, 1, self.cfg.mhc_streams, 1) if self.use_mhc else None
        h_loop_out = h_anchor

        for r in range(R_eff):
            blk_states = state["loop_block_states"][r] if R_eff > 1 else state["block_states"]
            le = (
                self.loop_embs[min(r, self.loop_embs.size(0) - 1)]
                if self.loop_embs is not None
                else None
            )
            if r == 0:
                if self.use_mhc:
                    if le is not None:
                        X = X + le.to(X.dtype)
                else:
                    if le is not None:
                        h = h + le.to(h.dtype)
            else:
                if self.use_mhc:
                    X = self.feedback_bridge.forward_streams(h_anchor, X, h_loop_out, e_feat=e_feat_c)
                    if le is not None:
                        X = X + le.to(X.dtype)
                else:
                    h = self.feedback_bridge.forward_single(h_anchor, h_loop_out, e_feat=e_feat_c)
                    if le is not None:
                        h = h + le.to(h.dtype)

            layer_step_states = []
            for i, blk in enumerate(self.blocks):
                if self.use_mhc:
                    h_in, gates = self.mhc_layers[i].read_in(X, e_feat=e_feat_c)
                    h_out, b_steps = blk.verify_chunk(h_in, blk_states[i], e_feat_chunk=film_e_c)
                    X = self.mhc_layers[i].write_out(X, h_out - h_in, gates)
                else:
                    h, b_steps = blk.verify_chunk(h, blk_states[i], e_feat_chunk=film_e_c)
                layer_step_states.append(b_steps)

            all_loop_step_states.append(layer_step_states)
            h_loop_out = self._readout_mhc(X) if self.use_mhc else h

        h_final = self._loop_readout_norm(h_loop_out, R_eff - 1)  # (B, Kc, D)
        neural_logits = self.lm_head(h_final)                      # (B, Kc, 256)

        # 3. Causal OOD Gate & Prior Fusion across Kc steps (exact match to forward_step)
        ood_ema_snaps = []
        prev_nlp_snaps = []
        ema_d = state["ood_ema_d"]
        prev_nlp = state["prev_neural_lp"]

        use_ood = (
            self.cfg.use_ood_adaptive_gate
            and surp_epi_c is not None
            and self.episodic_gate is not None
        )
        if use_ood:
            src = self.cfg.ood_gate_source
            use_static_ref = (src == "static") or (src == "auto" and surp_stat_c is not None)
            use_neural_ref = (src == "neural") or (src == "auto" and surp_stat_c is None)
            tau_list = []
            rho = self.cfg.ood_ema_rho
            for j in range(Kc):
                if use_static_ref:
                    s_ref_j = surp_stat_c[:, j]
                elif use_neural_ref:
                    cur_nlp = prev_nlp.gather(1, x_chunk[:, j].long().unsqueeze(-1)).squeeze(-1)
                    s_ref_j = (-cur_nlp / LN2).clamp(min=0.0, max=20.0)
                    prev_nlp = F.log_softmax(neural_logits[:, j, :].float(), dim=-1)
                else:
                    s_ref_j = None
                prev_nlp_snaps.append(prev_nlp)
                if s_ref_j is not None:
                    ema_d = rho * ema_d + (1.0 - rho) * (s_ref_j - surp_epi_c[:, j])
                    tau_j = torch.sigmoid(self.cfg.ood_gate_slope * (ema_d - self.cfg.ood_gate_threshold)).unsqueeze(-1)
                    tau_list.append(tau_j)
                ood_ema_snaps.append(ema_d)

            if tau_list:
                tau_c = torch.stack(tau_list, dim=1).to(neural_logits.dtype)  # (B, Kc, 1)
                base_neural_lp = F.log_softmax(neural_logits.float(), dim=-1).to(neural_logits.dtype)
                logits_c = (1.0 - self.cfg.ood_neural_damp * tau_c) * base_neural_lp
                if self.prior_gate is not None and log_p_next_c is not None and e_feat_c is not None:
                    gate_in = torch.cat([h_final, e_feat_c.to(h_final.dtype)], dim=-1)
                    lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in)) * (1.0 - tau_c)
                    logits_c = logits_c + lam * log_p_next_c.to(logits_c.dtype)
                if self.episodic_gate is not None and log_p_epi_c is not None and e_feat_c is not None:
                    gate_in_epi = torch.cat([h_final, e_feat_c.to(h_final.dtype)], dim=-1)
                    lam_epi = 1.5 * torch.sigmoid(self.episodic_gate(gate_in_epi))
                    lam_epi_ood = lam_epi + tau_c * (1.0 - lam_epi).clamp(min=0.0)
                    logits_c = logits_c + lam_epi_ood * log_p_epi_c.to(logits_c.dtype)
            else:
                logits_c = neural_logits
        else:
            logits_c = neural_logits
            if self.prior_gate is not None and log_p_next_c is not None and e_feat_c is not None:
                gate_in = torch.cat([h_final, e_feat_c.to(h_final.dtype)], dim=-1)
                lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in))
                logits_c = logits_c + lam * log_p_next_c.to(logits_c.dtype)
            if self.episodic_gate is not None and log_p_epi_c is not None and e_feat_c is not None:
                gate_in_epi = torch.cat([h_final, e_feat_c.to(h_final.dtype)], dim=-1)
                lam_epi = 1.5 * torch.sigmoid(self.episodic_gate(gate_in_epi))
                logits_c = logits_c + lam_epi * log_p_epi_c.to(logits_c.dtype)

        verify_ctx = {
            "Kc": Kc,
            "R_eff": R_eff,
            "prior_snaps": prior_snaps,
            "epi_undos": epi_undos,
            "all_loop_step_states": all_loop_step_states,
            "ood_ema_snaps": ood_ema_snaps,
            "prev_nlp_snaps": prev_nlp_snaps,
            "h_final": h_final,
        }
        return logits_c, verify_ctx

    @torch.no_grad()
    def commit_verify_chunk(
        self,
        state: dict,
        verify_ctx: dict,
        keep_len: int,
    ) -> dict:
        """Commit the first `keep_len` (1 <= keep_len <= Kc) verified bytes & roll back rejected draft steps."""
        Kc = int(verify_ctx["Kc"])
        R_eff = int(verify_ctx["R_eff"])
        assert 1 <= keep_len <= Kc
        j = keep_len - 1

        if verify_ctx["prior_snaps"]:
            state["prior_state"] = verify_ctx["prior_snaps"][j]
        if verify_ctx["epi_undos"] and keep_len < Kc:
            self.episodic_prior.rollback_steps(state["episodic_state"], verify_ctx["epi_undos"][keep_len:])
        if verify_ctx["ood_ema_snaps"]:
            state["ood_ema_d"] = verify_ctx["ood_ema_snaps"][j]
        if verify_ctx["prev_nlp_snaps"]:
            state["prev_neural_lp"] = verify_ctx["prev_nlp_snaps"][j]

        all_st = verify_ctx["all_loop_step_states"]
        if R_eff == 1:
            for i in range(len(self.blocks)):
                state["block_states"][i] = all_st[0][i][j]
        else:
            for r in range(R_eff):
                for i in range(len(self.blocks)):
                    state["loop_block_states"][r][i] = all_st[r][i][j]

        state["last_h_final"] = verify_ctx["h_final"][:, j, :]
        state["step_idx"] = int(state["step_idx"]) + keep_len
        return state
