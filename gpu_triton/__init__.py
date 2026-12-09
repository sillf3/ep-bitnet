"""EP-BitNet V5-Hippocampus GPU Triton G2 Acceleration Suite.

Includes:
  - Fused Triton RMSNorm & RMSNorm + INT8 Absmax Quantization (Training STE + Inference)
  - Real 2-bit Packed Ternary Weight (W2A8) Triton GEMV & INT8 Tensor-Core GEMM
  - SRAM-Resident Triton Chunkwise Gated Delta Rule (Exact Forward + Backward)
  - Drop-in V5 GPU Accelerator & Single-Launch CUDA Graphs Streaming Runner
"""

from .bitlinear_triton import (
    TritonBitLinearInfer,
    TritonBitLinearTrain,
    TritonFusedMultiBitLinearInfer,
    fused_act_quant_int8,
    fused_act_quant_ste,
    fused_rms_norm_act_quant_int8,
    fused_rms_norm_act_quant_ste,
    fused_weight_ternary_ste,
    pack_ternary_weights_2bit,
    triton_w2a8_linear,
    triton_w2a8_matmul,
    unpack_ternary_weights_2bit,
)
from .delta_triton import triton_chunkwise_gated_delta_rule
from .v5_gpu_accel import TritonRMSNorm, V5CUDAGraphRunner, accelerate_v5_model

__all__ = [
    "pack_ternary_weights_2bit",
    "unpack_ternary_weights_2bit",
    "fused_act_quant_int8",
    "fused_rms_norm_act_quant_int8",
    "fused_act_quant_ste",
    "fused_rms_norm_act_quant_ste",
    "fused_weight_ternary_ste",
    "triton_w2a8_matmul",
    "triton_w2a8_linear",
    "TritonBitLinearTrain",
    "TritonBitLinearInfer",
    "TritonFusedMultiBitLinearInfer",
    "triton_chunkwise_gated_delta_rule",
    "TritonRMSNorm",
    "accelerate_v5_model",
    "V5CUDAGraphRunner",
]
