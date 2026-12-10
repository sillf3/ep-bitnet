"""BitNet b1.58 ternary quantization layers (memory-efficient STE) and RMSNorm."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class _ActQuantInt8STE(torch.autograd.Function):
    """Zero-extra-activation-memory per-token absmax INT8 quantization with identity STE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
        return torch.clamp(torch.round(x * scale), -128.0, 127.0) / scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _WeightQuantTernarySTE(torch.autograd.Function):
    """Zero-extra-memory absmean ternary {-1, 0, +1} weight quantization with identity STE."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, eps: float) -> torch.Tensor:
        gamma = w.abs().mean().clamp(min=eps)
        return torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class BitLinear(nn.Module):
    """BitNet b1.58 linear layer: ternary {-1, 0, +1} weights + per-token INT8 activations."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        eps: float = 1e-5,
        pre_norm: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.norm = RMSNorm(in_features, eps=eps) if pre_norm else nn.Identity()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.norm(x)
        if not self.training:
            ver = self.weight._version
            cached_wt = getattr(self, "_cached_w_tern", None)
            if cached_wt is None or getattr(self, "_cached_wq_ver", -1) != ver or cached_wt.device != self.weight.device:
                with torch.no_grad():
                    gamma = self.weight.abs().mean().clamp(min=self.eps)
                    cached_wt = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
                    self._cached_w_tern = cached_wt
                    self._cached_gamma = gamma
                    self._cached_wq_ver = ver
            # Exact-integer factored BitLinear matmul: F.linear(x_int, w_tern) * (gamma / scale)
            # In FP32, integer partial sums <= 128*K << 2^24 are 100% associative (zero M=1 vs M=4 drift!)
            scale = 127.0 / x_n.abs().amax(dim=-1, keepdim=True).clamp(min=self.eps)
            x_int = torch.clamp(torch.round(x_n * scale), -128.0, 127.0)
            out = F.linear(x_int, cached_wt.to(x_int.dtype)) * (self._cached_gamma.to(x_int.dtype) / scale)
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out
        else:
            if getattr(self, "_cached_w_tern", None) is not None:
                self._cached_w_tern = None
                self._cached_gamma = None
                self._cached_wq_ver = -1
            x_q = _ActQuantInt8STE.apply(x_n, self.eps)
            w_q = _WeightQuantTernarySTE.apply(self.weight, self.eps)
            return F.linear(x_q, w_q.to(x_q.dtype), self.bias.to(x_q.dtype) if self.bias is not None else None)


def make_linear(
    in_features: int,
    out_features: int,
    use_bitlinear: bool,
    bias: bool = False,
    pre_norm: bool = True,
) -> nn.Module:
    """Factory returning BitLinear (1.58-bit) or standard nn.Linear."""
    if use_bitlinear:
        return BitLinear(in_features, out_features, bias=bias, pre_norm=pre_norm)
    return nn.Linear(in_features, out_features, bias=bias)


def model_size_report(model: nn.Module) -> dict[str, float]:
    """Compute parameter counts and effective packed weight size (MB).

    - BitLinear weights: 1.585 bits / param (ternary {-1, 0, +1})
    - Other params (embeddings, norms, biases, non-quantized linear): 16 bits / param (BF16)
    """
    total_params = 0
    bit_params = 0
    fp16_params = 0

    bit_weight_ids: set[int] = set()
    for m in model.modules():
        if isinstance(m, BitLinear):
            bit_weight_ids.add(id(m.weight))

    for p in model.parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        total_params += n
        if id(p) in bit_weight_ids:
            bit_params += n
        else:
            fp16_params += n

    packed_bytes = (bit_params * 1.5849625 + fp16_params * 16.0) / 8.0
    bf16_bytes = (total_params * 16.0) / 8.0
    return {
        "total_params": float(total_params),
        "total_params_m": total_params / 1e6,
        "bit_params_m": bit_params / 1e6,
        "fp16_params_m": fp16_params / 1e6,
        "quant_ratio": bit_params / max(total_params, 1),
        "bf16_size_mb": bf16_bytes / (1024**2),
        "packed_size_mb": packed_bytes / (1024**2),
    }
