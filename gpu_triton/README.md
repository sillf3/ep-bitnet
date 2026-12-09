# `gpu_triton/` — EP-BitNet v5-Hippocampus GPU Triton G2 Acceleration Suite

Native Triton GPU kernels and full-model CUDA Graph acceleration for **EP-BitNet v5-Hippocampus** (verified on NVIDIA RTX 5070 Blackwell `sm_120`, Python 3.12, PyTorch 2.11+cu128, `triton-windows 3.7.1`; compatible with Linux Triton 3.x on Ampere / Ada / Hopper / Blackwell).

## Modules

| File | Description |
| :--- | :--- |
| `bitlinear_triton.py` | 4-slab contiguous real 2-bit ternary packing (`0.25 bytes/weight`, `8×` smaller than BF16), fused `RMSNorm + INT8` quantization (STE training & inference), `W2A8` GEMV & native INT8 Tensor Core (`s8×s8→s32`) GEMM, horizontal `TritonFusedMultiBitLinearInfer` (QKV / Gate+Up). |
| `delta_triton.py` | 4-stage SRAM-resident `triton_chunkwise_gated_delta_rule` (exact forward + analytical backward for all 5 inputs `q, k, v, log_alpha, eta`; zero Python chunk loops, zero `solve_triangular`, zero 5D HBM intermediates; exact block-16 Schur inversion). |
| `v5_gpu_accel.py` | `TritonRMSNorm`, non-invasive `accelerate_v5_model(model, mode="train"|"infer")`, fused single-step `_delta_step_fused_kernel`, Triton-fused `OnlineEpisodicPrior` stepper, branchless GPU static prior stepper, and full-model `V5CUDAGraphRunner`. |
| `verify_and_bench_gpu.py` | 5-Gate automated verification & hardware benchmark suite against trained V5 checkpoints and `enwik8`. |
| `plot_gpu_benchmark.py` | Generates 300-DPI 4-panel publication figure `results/v5_gpu_triton/fig_gpu_triton_benchmark.{png,pdf}`. |

## Quick Usage

### 1. Accelerate Training (`2.3×–3.5×` faster, `-32% ~ -38%` peak VRAM)
```python
from gpu_triton import accelerate_v5_model

accelerate_v5_model(model, mode="train", dot_precision="tf32")
# Train normally with torch.amp.autocast("cuda", dtype=torch.bfloat16) + AdamW!
```

### 2. Real 2-Bit Packed Streaming & Batched Serving (`1,591 B/s` @ `B=1`, `105.6 KB/s` @ `B=128`)
```python
from gpu_triton import accelerate_v5_model, V5CUDAGraphRunner

model = model.to("cuda").to(torch.bfloat16).eval()
accelerate_v5_model(model, mode="infer", fuse_projections=True)  # 21.94 MB -> 2.74 MB BitLinear VRAM!

runner = V5CUDAGraphRunner(model, prior=prior, batch_size=64, dtype=torch.bfloat16)
logits = runner.step(x_t)  # Single cudaGraphLaunch per byte!
```

### 3. Reproduce the Full 5-Gate Hardware Acceptance Suite
```powershell
.\.venv\Scripts\python.exe gpu_triton\verify_and_bench_gpu.py
.\.venv\Scripts\python.exe gpu_triton\plot_gpu_benchmark.py
```

See full verified results in [`results/v5_gpu_triton/GPU_TRITON_ACCEPTANCE_REPORT.md`](../results/v5_gpu_triton/GPU_TRITON_ACCEPTANCE_REPORT.md).
