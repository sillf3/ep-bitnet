# `epzip` — Zero-Dependency C++20 + AVX2 / AVX-512 CPU Engine for EP-BitNet v5-Hippocampus

Standalone native C++20 inference and 32-bit lossless arithmetic compression engine for `V5_Hippocampus_OOD_BitNet` (1.58-bit slow neocortex + Surprise-Gated Delta fast-weight hippocampus + $O(1)$ hash-chained `OnlineEpisodicPrior` + `1.41 MB` Order-1-backed `CompactStaticPrior` + Causal Surprise-Gap OOD Gate).

## Architecture & Real 2-Bit Kernels

All 1.58-bit `BitLinear` weights (`w in {-1, 0, +1}`) are exported to real 2-bit packed bytes (`4 weights / byte`, encoding `u = w + 1 in {0, 1, 2}`) in a single self-contained `.epzmodel` binary:
- **12M Flagship (`base`)**: `5.813 MB` total on disk (`2.742 MB` 2-bit BitLinear + `1.663 MB` misc FP32 + `1.407 MB` static prior) — 100% resident in CPU L3 cache!
- **5.5M (`small6`)**: `3.738 MB` total on disk (`1.242 MB` 2-bit BitLinear + `1.089 MB` misc FP32 + `1.407 MB` static prior).

Five exact-parity `BitLinear` GEMV backends are built into `bitlinear_kernels.hpp`:
1. `scalar`: Pure C++ multiplication-free add/sub reference (`0.00e+00` ground truth).
2. `fp32`: Honest same-language C++ AVX2/AVX-512 FMA float32 baseline (4-row tiled).
3. `avx2`: Universal AVX2 multiplication-free 2-bit unpack + `VPSIGNB` + `VPMADDUBSW`.
4. `tmac`: Microsoft T-MAC style 4-bit register LUT (`VPSHUFB`, 32 output rows in parallel, zero multiplications).
5. `avx512`: Native AVX-512 VNNI 2-bit `VPDPBUSD` (8-row tiled, 256 weights per 64-byte cache-line load) using the exact algebraic identity:
   $$\sum_{j} w_j q_j = \sum_{j} (u_j - 1) q_j = \sum_{j} u_j q_j - \sum_{j} q_j$$

Additional CPU optimizations:
- **Fused QKV & GateUp** projections (single `int8` activation quantization per block).
- **O(1) Lazy Hash-Chained Ring Buffer** for `OnlineEpisodicPrior` (`~1.7 us/byte`, `< 1%` total runtime, exact match to PyTorch dense ring buffer across wrap-around).
- **16-wide AVX-512 / 8-wide AVX2 IEEE-accurate `exp`/`SiLU`/`Sigmoid`/`SwiGLU`** (`< 1.5e-7` relative error).
- **Exact 32-bit integer streaming Arithmetic Coder** matching `src/compress.py`.

## Build & Run

```bash
# 1. Export trained PyTorch checkpoint + compact static prior -> single .epzmodel binary
python epzip_cpp/export_epzip.py \
  --ckpt results/v5_phase2_local/part3_base12m_flagship/V5_Hippocampus_OOD_BitNet_best.pt \
  --prior data/prior_cache/prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt \
  --out results/v5_cpu_epzip/epzip_v5_base12m.epzmodel

# 2. Compile zero-dependency C++20 binary (GCC / Clang with AVX2/AVX-512 & OpenMP)
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Wno-unused-parameter \
  -static-libgcc -static-libstdc++ epzip_cpp/epzip.cpp -o epzip_cpp/epzip.exe

# 3. Compress & decompress any file losslessly (bit-exact!)
./epzip_cpp/epzip.exe compress   results/v5_cpu_epzip/epzip_v5_base12m.epzmodel input.txt output.epz avx512 1
./epzip_cpp/epzip.exe decompress results/v5_cpu_epzip/epzip_v5_base12m.epzmodel output.epz recovered.txt avx512 1

# 4. Pure CPU autoregressive byte generation (5.8K-7.7K bytes/s) & persistent-hippocampus REPL
./epzip_cpp/epzip.exe generate results/v5_cpu_epzip/epzip_v5_base12m.epzmodel "In computer science, " 512 0.8 32 avx512 42
./epzip_cpp/epzip.exe repl     results/v5_cpu_epzip/epzip_v5_base12m.epzmodel 400 0.75 32 avx512

# 5. Run full 5-gate automated acceptance suite
python epzip_cpp/verify_and_bench_epzip.py
```

## Verified Acceptance Highlights (AMD Ryzen Zen 5, 12M Flagship `5.813 MB`)

Full 5-gate acceptance report: [`results/v5_cpu_epzip/EPZIP_ACCEPTANCE_REPORT.md`](../results/v5_cpu_epzip/EPZIP_ACCEPTANCE_REPORT.md)

| Engine / Backend (12M `V5_Hippocampus_OOD_BitNet`, 100% Bit-Exact) | Encode Throughput | Decode Throughput | vs. C++ AVX-512 FP32 | vs. PyTorch CPU | vs. PyTorch GPU Loop |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PyTorch CUDA (RTX 5070 Python loop) | `55.3 B/s` | `55.3 B/s` | `0.05x` | `0.50x` | `1.0x` |
| PyTorch CPU (Python loop) | `111.0 B/s` | `109.9 B/s` | `0.10x` | `1.0x` | `2.0x` |
| C++ `FP32_SIMD` (1 core, AVX-512 FMA) | `1,090.1 B/s` | `1,103.9 B/s` | `1.00x` | `9.8x` | `19.7x` |
| C++ 2-bit `AVX2_VPSIGNB` (1 core, mul-free) | `4,040.8 B/s` | `4,025.2 B/s` | `3.71x` | `36.4x` | `73.1x` |
| C++ 2-bit `AVX2_TMAC_LUT` (1 core, T-MAC) | `4,355.4 B/s` | `4,382.3 B/s` | `4.00x` | `39.2x` | `78.8x` |
| **C++ 2-bit `AVX512_VNNI` (1 core)** | **`5,549–5,835 B/s`** | **`5,636–5,852 B/s`** | **`5.09x–5.22x`** | **`50.0x–52.6x`** | **`100.3x–105.5x`** |
| **C++ 2-bit `AVX512_VNNI` (16-stream parallel)** | **`43,913.5 B/s`** | **`42,729.8 B/s`** | **`9.35x`** | **`396x`** | **`794x`** |

- **Exact Kernel Parity**: `0.00e+00` error across all 2-bit SIMD backends (`AVX2_VPSIGNB`, `AVX2_TMAC_LUT`, `AVX512_VNNI`) vs. `SCALAR_TERNARY`.
- **End-to-End Parity (`L=2,500 > W=2,048` wrap-around)**: `7.63e-06` initial error, `3.5e-04` BPB diff vs. PyTorch CPU.
- **64 KB Real `enwik8` Stress Test**: `65,536 B -> 12,359 B` (**`1.509 BPB`** vs. `zstd -19` `2.887 BPB`, **47.7% smaller**), **100% SHA-256 bit-exact**.
