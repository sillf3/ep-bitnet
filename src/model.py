"""Unified Byte-Level Model supporting all 7 Ablation Configurations (B0, B1, F0, A1-A4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import (
    CausalDepthwiseConv1d,
    EntropyFiLM,
    LinearSSMBlock,
    SwiGLUFFN,
    TransformerBlock,
)
from .bitlinear import RMSNorm, make_linear
from .chunking import (
    CausalPatcher,
    compute_entropy_boundaries,
    compute_fixed_boundaries,
)
from .prior import GPUByteNgramPrior


@dataclass
class ModelConfig:
    """Configuration defining any baseline or ablation variant."""

    name: str
    backbone_type: str = "linear_ssm"  # "transformer" or "linear_ssm"
    use_bitlinear: bool = True         # 1.58-bit ternary weights vs BF16
    chunk_mode: str = "entropy"        # "none", "entropy", "fixed"
    fixed_stride: int = 4              # used when chunk_mode == "fixed"
    max_chunk_len: int = 8             # cap for entropy chunking
    use_prior_residual: bool = True    # add gated log P_stat to final logits
    prior_dropout: float = 0.0         # V3: randomly drop prior residual during training
    aux_neural_loss_weight: float = 0.0  # V3: unshadowed CE loss directly on pure neural logits
    prior_gate_init_bias: float = 0.0  # V3: negative bias starts neural-first (no early crutch)
    use_entropy_film: bool = True      # inject entropy/probability FiLM & gate mod in each layer
    use_entropy_mod: bool = False      # V2-B: strictly causal Entropy-Bypass Mixture-of-Depths
    mod_threshold: float = 0.0         # causal threshold on 0.5*(S_norm + H_norm); 0.0 ~= 48.5% active

    vocab_size: int = 256
    d_model: int = 384
    d_local: int = 192
    n_layers: int = 6
    n_heads: int = 6
    ffn_mult: float = 2.667            # SwiGLU hidden dim ~= round(d * ffn_mult / 64) * 64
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
    "small": {"d_model": 256, "d_local": 128, "n_layers": 4, "n_heads": 4, "hier_layers": 4},   # ~3.6M
    "base":  {"d_model": 384, "d_local": 192, "n_layers": 6, "n_heads": 6, "hier_layers": 5},   # ~11.9M
    "large": {"d_model": 512, "d_local": 256, "n_layers": 8, "n_heads": 8, "hier_layers": 7},   # ~28.5M
}


def get_ablation_configs(scale: str = "base") -> Dict[str, ModelConfig]:
    """Return matched-parameter benchmark & ablation configs at scale in {small, base, large}."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_PRESETS.keys())}")
    sp = SCALE_PRESETS[scale]
    dm, dl, nl, nh, hl = sp["d_model"], sp["d_local"], sp["n_layers"], sp["n_heads"], sp["hier_layers"]

    return {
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
        # --- V2 Breakthrough Variants (Eliminating cross-chunk o_{m-1} latency) ---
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
        # --- V3 Anti-Shadowing Variants (Eliminating Prior Crutch / Gradient Shadowing) ---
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
    """Unified byte-level language model covering B0, B1, F0, and A1-A4."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.is_hierarchical = cfg.chunk_mode in ("entropy", "fixed")

        emb_dim = cfg.d_local if self.is_hierarchical else cfg.d_model
        self.byte_emb = nn.Embedding(cfg.vocab_size, emb_dim)

        # Optional causal entropy input embedding when FiLM is active
        if cfg.use_entropy_film:
            self.ent_in_proj = nn.Linear(3, emb_dim)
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
            # Fuse byte local feature + previous patch context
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

        # Main backbone blocks
        main_ffn = cfg.ffn_hidden(cfg.d_model)
        blocks = []
        for _ in range(cfg.n_layers):
            if cfg.backbone_type == "transformer":
                blocks.append(
                    TransformerBlock(
                        dim=cfg.d_model,
                        n_heads=cfg.n_heads,
                        ffn_hidden=main_ffn,
                        max_seq_len=cfg.max_seq_len,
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
                        chunk_size=cfg.chunk_attn_size,
                    )
                )
            else:
                raise ValueError(f"Unknown backbone_type: {cfg.backbone_type}")
        self.blocks = nn.ModuleList(blocks)

        out_dim = cfg.d_local if self.is_hierarchical else cfg.d_model
        self.final_norm = RMSNorm(out_dim)
        # Keep tiny 256-way LM head in full precision (standard BitNet b1.58 practice)
        self.lm_head = nn.Linear(out_dim, cfg.vocab_size, bias=False)

        # Entropy-gated residual fusion weight for log P_stat
        if cfg.use_prior_residual:
            self.prior_gate = nn.Sequential(
                nn.Linear(out_dim + 3, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.prior_gate[-1].weight)
            nn.init.constant_(self.prior_gate[-1].bias, cfg.prior_gate_init_bias)
        else:
            self.prior_gate = None

        # Differentiable routing amplitude gate for Causal Entropy-Bypass MoD (V2-B)
        if cfg.use_entropy_mod:
            assert not self.is_hierarchical and cfg.n_layers >= 3, (
                "Entropy-MoD requires flat backbone with n_layers >= 3"
            )
            self.mod_gate = nn.Sequential(
                nn.Linear(cfg.d_model + 3, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            # Initialize near 2 * sigmoid(0) = 1.0 for clean residual flow at step 0
            nn.init.zeros_(self.mod_gate[-1].weight)
            nn.init.zeros_(self.mod_gate[-1].bias)
        else:
            self.mod_gate = None

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.byte_emb.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def needs_prior(self) -> bool:
        return (
            self.cfg.chunk_mode == "entropy"
            or self.cfg.use_prior_residual
            or self.cfg.use_entropy_film
            or self.cfg.use_entropy_mod
        )

    def forward(
        self,
        x: torch.Tensor,
        prior: Optional[GPUByteNgramPrior] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass returning logits (B, T, 256) and diagnostic stats."""
        B, T = x.shape
        stats: Dict[str, float] = {
            "avg_patch_len": 1.0,
            "prior_gate_mean": 0.0,
            "active_compute_ratio": 1.0,
        }

        log_p_next: Optional[torch.Tensor] = None
        e_feat: Optional[torch.Tensor] = None
        surprise_curr: Optional[torch.Tensor] = None

        if self.needs_prior():
            assert prior is not None, f"Model {self.cfg.name} requires a GPUByteNgramPrior!"
            log_p_next, entropy_next, surprise_curr = prior(x)
            e_feat = prior.normalized_entropy_features(entropy_next, surprise_curr)

        h = self.byte_emb(x)
        if self.ent_in_proj is not None and e_feat is not None:
            h = h + self.ent_in_proj(e_feat.to(h.dtype))

        if self.is_hierarchical:
            # Stage 1: Local causal byte encoder
            for blk in self.local_encoder:
                h = blk(h, e_feat=e_feat if self.cfg.use_entropy_film else None)

            # Stage 2: Causal chunking (entropy-driven or fixed-stride)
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
            stats["active_compute_ratio"] = 1.0 / max(meta.avg_patch_len, 1.0)

            # Stage 3: Main backbone at compressed patch resolution M << T
            for blk in self.blocks:
                z = blk(z, e_feat=patch_e if self.cfg.use_entropy_film else None)

            # Stage 4: Strictly causal unpack (o_{m-1}) + local byte decoder
            patch_ctx = self.patcher.unpack_causal(z, meta)
            h = h + self.dec_fuse(torch.cat([h, patch_ctx], dim=-1))
            for blk in self.local_decoder:
                h = blk(h, e_feat=e_feat if self.cfg.use_entropy_film else None)
        elif self.cfg.use_entropy_mod:
            # V2-B: Strictly Causal Entropy-Bypass Mixture-of-Depths (MoD)
            # Layer 0 (dense entry) -> Middle Layers 1..L-2 (ONLY high-entropy bytes) -> Layer L-1 (dense exit)
            assert e_feat is not None
            film_e = e_feat if self.cfg.use_entropy_film else None

            # Layer 0: full byte resolution entry mixing
            h = self.blocks[0](h, e_feat=film_e)

            # Strictly causal per-byte difficulty score (depends ONLY on x_{<=t})
            difficulty = 0.5 * e_feat[..., 0] + 0.5 * e_feat[..., 1]  # (B, T)
            active = difficulty > self.cfg.mod_threshold
            active[:, 0] = True  # guarantee >= 1 active byte per sequence

            pos_in_sub = torch.cumsum(active.to(torch.int64), dim=1) - 1  # (B, T)
            n_active_per_row = active.sum(dim=1)  # (B,)
            M_act = int(n_active_per_row.max().item())

            # Pack active bytes (unique slot per active byte, zero Python loops)
            D = h.size(-1)
            active_f = active.unsqueeze(-1).to(h.dtype)
            idx_d = pos_in_sub.unsqueeze(-1).expand(B, T, D)
            x_sub = torch.zeros(B, M_act, D, device=h.device, dtype=h.dtype)
            x_sub.scatter_add_(1, idx_d, h * active_f)

            E_dim = e_feat.size(-1)
            idx_e = pos_in_sub.unsqueeze(-1).expand(B, T, E_dim)
            e_sub = torch.zeros(B, M_act, E_dim, device=h.device, dtype=e_feat.dtype)
            e_sub.scatter_add_(1, idx_e, e_feat * active.unsqueeze(-1).to(e_feat.dtype))

            # Boolean valid mask for active subsequence (eliminates padding FLOPs in SwiGLU FFN)
            valid_sub = torch.arange(M_act, device=h.device).unsqueeze(0) < n_active_per_row.unsqueeze(1)

            # Deep core layers 1 .. L-2 run ONLY on high-entropy subsequence
            z_sub = x_sub
            for blk in self.blocks[1:-1]:
                z_sub = blk(
                    z_sub,
                    e_feat=e_sub if self.cfg.use_entropy_film else None,
                    valid_mask=valid_sub,
                )

            # Differentiable routing amplitude gate on accumulated deep-core residual
            gate_in = torch.cat([z_sub, e_sub.to(z_sub.dtype)], dim=-1)
            r_w = 2.0 * torch.sigmoid(self.mod_gate(gate_in))  # (B, M_act, 1)
            delta_sub = (z_sub - x_sub) * r_w

            # Scatter deep residual back to active bytes (inactive bytes take pure identity skip)
            delta_full = torch.gather(delta_sub, 1, idx_d)
            h = h + delta_full * active_f

            # Layer L-1: full byte resolution exit mixing
            h = self.blocks[-1](h, e_feat=film_e)

            mid_ratio = float(active.float().mean().item())
            n_mid = len(self.blocks) - 2
            stats["active_compute_ratio"] = (2.0 + n_mid * mid_ratio) / float(len(self.blocks))
        else:
            # Flat dense sequence model (B0 Transformer / B1 Linear-SSM / V2-A Flat EP-BitNet)
            for blk in self.blocks:
                h = blk(h, e_feat=e_feat if self.cfg.use_entropy_film else None)

        h = self.final_norm(h)
        neural_logits = self.lm_head(h)
        logits = neural_logits
        self._last_neural_logits: Optional[torch.Tensor] = None

        if self.prior_gate is not None and log_p_next is not None and e_feat is not None:
            gate_in = torch.cat([h, e_feat.to(h.dtype)], dim=-1)
            # Gate in [0, 1.5] so model can amplify or mute prior flexibly per byte
            lam = 1.5 * torch.sigmoid(self.prior_gate(gate_in))  # (B, T, 1)
            if self.training and self.cfg.prior_dropout > 0.0:
                keep_prob = 1.0 - self.cfg.prior_dropout
                drop_mask = (
                    torch.rand((B, T, 1), device=logits.device, dtype=logits.dtype) < keep_prob
                ).to(logits.dtype)
                lam_eff = lam * drop_mask
            else:
                lam_eff = lam
            logits = neural_logits + (lam_eff * log_p_next.to(logits.dtype))
            stats["prior_gate_mean"] = float(lam.detach().mean().item())
            if self.training and self.cfg.aux_neural_loss_weight > 0.0:
                self._last_neural_logits = neural_logits

        return logits, stats
