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
- **O(1) Lazy Hash-Chained Ring Buffer** for `OnlineEpisodicPrior` (`~2.8 us/byte`, exact match to PyTorch dense ring buffer across wrap-around).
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

# 4. Run full 5-gate automated acceptance suite
python epzip_cpp/verify_and_bench_epzip.py
```
