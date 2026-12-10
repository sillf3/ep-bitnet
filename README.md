# EP-BitNet: A 3.35 MB 1.58-Bit Complementary-Learning-Systems Byte Language Model with Recurrent Latent Reasoning, Speculative Decoding, and Native AVX-512 / Triton Co-Design

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25055814.svg)](https://doi.org/10.5281/zenodo.25055814)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-19--Page%20PDF-b31b1b.svg)](paper_arxiv/EP_BitNet_Technical_Report.pdf)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![C++20 AVX-512](https://img.shields.io/badge/C%2B%2B20%20epzip-10.14x%20vs%20FP32%20%7C%20348.5%20GOPS-0284C7.svg)](epzip_cpp/README.md)
[![GPU Triton G2](https://img.shields.io/badge/Blackwell%20Triton%20G2-18.53x%20Delta%20%7C%20105.6%20KB%2Fs-16A34A.svg)](gpu_triton/README.md)
[![3.35 MB ZeroStatic](https://img.shields.io/badge/3.35%20MB%20ZeroStatic-1.4087%20(L2048:%201.3738)-2563EB.svg)](results/V6_REASONER_MASTER_REPORT.md)
[![MTP-4 Lossless](https://img.shields.io/badge/MTP--4%20Lossless%20Gen-2.25x%20GPU%20%7C%201.96x%20CPU-7C3AED.svg)](results/V6_REASONER_MASTER_REPORT.md)
[![Causality Tested](https://img.shields.io/badge/Causality%20%26%20SHA--256-All%20V1--V6%20Verified-brightgreen.svg)](tests/test_v6.py)

**EP-BitNet** is a tokenizer-free ($V=256$ raw bytes), constant-memory ($O(1)$ inference state) byte-level sequence architecture and full-stack hardware co-design built around **Complementary Learning Systems (CLS)**:

1. **Slow 1.58-Bit Ternary Neocortex (`Single-Norm BitLinear`)** with exact-integer factored evaluation (`10,000x` lower parallel-vs.-streaming drift);
2. **Fast Neural Surprise-Gated Delta Hippocampus (`SurpriseGatedDeltaMixer`)** maintaining strictly **$O(1)$ associative state** (`0.699 MB` at $L=16{,}384$ — **412× smaller** than a matched Transformer KV-cache);
3. **Zero-Pretraining Dual-Scale Nonparametric Online Hippocampus (`OnlineEpisodicPrior`)** ($W_{\text{short}}=2\,$KB + $W_{\text{long}}=64\,$KB, including disjoint **Order-`3L`** for 3-byte UTF-8 CJK characters) fused via a strictly causal, anti-shadowing **Asymmetric OOD Log-Opinion Pool**;
4. **EP-BitNet v6-Reasoner** decoupling reasoning depth from parameter footprint via **Surprise-Modulated `mHC`** ($K=4$ Birkhoff-polytope streams), **Shared-Weight Recurrent Latent Loops (`R=2`, 0 extra `BitLinear` weights)** with a manifold-preserving convex feedback bridge, and strippable **Sequential Byte `MTP-4`** lossless speculative decoding;
5. **Two Bit-Verified Native Execution Engines**: zero-dependency **C++20 `epzip`** (`AVX-512 VNNI` / `AVX2` / `T-MAC LUT`, 100% SHA-256 bit-exact streaming arithmetic codec + native CPU generator/REPL) and **Blackwell `Triton G2`** (`SRAM-resident Delta`, real 2-bit `W2A8` INT8 Tensor Cores, and full-model CUDA Graphs).

All experiments, ablations, and benchmarks in this repository were trained and verified end-to-end on a **single 8 GB laptop GPU (RTX 5070)** and **AMD Ryzen Zen 5 CPU**.

---

### Quick Navigation

- **Full-Stack Technical Report (19-Page PDF)**: [`paper_arxiv/EP_BitNet_Technical_Report.pdf`](paper_arxiv/EP_BitNet_Technical_Report.pdf) | **Zenodo Preprint DOI**: [`10.5281/zenodo.25055814`](https://doi.org/10.5281/zenodo.25055814) | LaTeX Source: [`paper_arxiv/main.tex`](paper_arxiv/main.tex) | Source Bundle: [`paper_arxiv/EP_BitNet_arXiv_Submission.zip`](paper_arxiv/EP_BitNet_arXiv_Submission.zip)
- **Native C++20 Edge Engine (`epzip`, EPZ2 + `3L`)**: [`epzip_cpp/README.md`](epzip_cpp/README.md) | Acceptance Report: [`results/v5_cpu_epzip/EPZIP_ACCEPTANCE_REPORT.md`](results/v5_cpu_epzip/EPZIP_ACCEPTANCE_REPORT.md)
- **GPU `Triton G2` Kernel Suite (`gpu_triton`)**: [`gpu_triton/README.md`](gpu_triton/README.md) | Acceptance Report: [`results/v5_gpu_triton/GPU_TRITON_ACCEPTANCE_REPORT.md`](results/v5_gpu_triton/GPU_TRITON_ACCEPTANCE_REPORT.md)
- **Milestone Experiment Reports & Raw JSON Logs**:
  - **V6-Reasoner** (`mHC` + Recurrent Loops + `MTP-4` + Tier-2 `3L`): [`results/V6_REASONER_MASTER_REPORT.md`](results/V6_REASONER_MASTER_REPORT.md)
  - **V5.1-Scaling** (Iso-token `5.5M -> 12M -> 28.5M`, Dual-Scale 64 KB, `EPZ2` 10.14×): [`results/V51_SCALING_MASTER_REPORT.md`](results/V51_SCALING_MASTER_REPORT.md)
  - **V5-Hippocampus** (CLS Core, OOD Gate, Real-Wiki NIAH, 3-Seed Audit): [`results/V5_MASTER_REPORT.md`](results/V5_MASTER_REPORT.md)
  - **V4 Archive** (1.41 MB Prior + Anti-Shadowing + Entropy-MoD, preserved at tag `v4-report`): [`results/V4_MASTER_REPORT.md`](results/V4_MASTER_REPORT.md) | [`paper/main.tex`](paper/main.tex)

<p align="center">
  <img src="paper_arxiv/figures/fig1_architecture.png" alt="Full-Stack Architecture of EP-BitNet" width="100%"/>
</p>

---

## Headline Verified Findings

### 1. Sub-4 MB Zero-Table Pareto Breakthrough on Full 90 MB `enwik8`
All V5.1 and V6 `enwik8` models follow a strict **100% iso-token full-epoch protocol** (`98.30 MB = 1.09 epochs`, $L=1024$, evaluated over complete **5 MB Val** & **5 MB Test** splits):

| Model (Full 5 MB `enwik8` Test) | Params | Deployed Size (Stripped) | $O(1)$ State? | Test BPB ($L=1024$) ↓ | Test BPB ($L=2048$) ↓ |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `Ext_GatedDeltaNet_BF16` (ICLR '25, 12M) | 11.74M | 22.40 MB | Yes | 1.4312 | 1.4044 |
| `Ext_RoPE_Transformer_BF16` (12M) | 11.48M | 21.90 MB | No ($O(N)$) | 1.3820 | — |
| `Ext_GatedDeltaNet_BF16` (ICLR '25, 28.5M) | 28.14M | 53.68 MB | Yes | 1.4050 | 1.3763 |
| **`base_V6_ZeroStatic_BitNet` (12M, 0 Static Table)** | **12.12M** (12.79M) | **3.35 MB** | **Yes** | **1.4087** | **1.3738** |
| `base_V6_Full_BitNet` (12M, +1.41 MB Static) | 12.14M (12.80M) | 4.79 MB | Yes | 1.4136 | 1.3799 |
| `base_V6_Full_BF16` (12M, `mHC + Loop R=2`) | 12.13M (12.79M) | 24.54 MB | Yes | **1.3526** | **1.3203** |
| `large_V51_Hipp_BitNet` (28.5M, 1.58-bit) | 28.48M | 7.97 MB | Yes | 1.3807 | 1.3487 |
| **`large_V51_Hipp_BF16` (28.5M, V5.1)** | **28.46M** | **55.70 MB** | **Yes** | **1.3308** | **1.2992** |

*(V6 parameter counts show stripped compression core / full model including strippable `MTP-4` heads.)*

- **16.0× Smaller Pareto Win**: Table-free **`3.35 MB` `base_V6_ZeroStatic_BitNet`** (`1.3738 BPB` @ $L=2048$) outperforms a **16.0× larger `53.68 MB`** 28.5M BF16 `Gated DeltaNet` (`1.3763 BPB`), breaks **sub-2.0 BPB on zero-shot CPython 3.12 stdlib (`1.9908`)**, and achieves our **#1 neural BPB on classical Chinese UTF-8 (`4.1481`)**.
- **Shrinking 1.58-Bit Quantization Gap (`-41%`)**: Scaling from `5.5M -> 12M -> 28.5M` narrows the 1.58-bit vs. BF16 gap monotonically from `+0.0846 -> +0.0634 -> +0.0499 BPB` while BF16 breaks **`1.30 BPB` (`1.2992`)**.
- **Adaptive Early-Exit & Stateful-SSM Staleness Finding**: Post-hoc masked `EE(0.0)` (under dense Loop-1 state) traces an upper bound of `1.3595` BF16 / `1.4209` BitNet at `73.7%` active FLOPs. Auditing *true state-skipping streaming* (`skip_deep_b1=True`, 8,192 B test audit in [`streaming_early_exit_audit.json`](results/v6_reasoner/part4_eval_spec_ac/streaming_early_exit_audit.json)) reveals a `+0.0150`–`+0.0171` BPB state-staleness penalty (falling behind dense `R=1` on BF16 and ZeroStatic despite `1.30×–1.40×` speedup), demonstrating that stateful recurrent-depth SSMs need skip-aware training or FFN-only skipping rather than naive zero-retraining state skipping.

<p align="center">
  <img src="paper_arxiv/figures/fig2_scaling_and_avx512.png" alt="Iso-Token Scaling Law and AVX-512 Cache-Residency Scaling" width="100%"/>
</p>
<p align="center">
  <img src="paper_arxiv/figures/fig5_enwik8_v6_depth.png" alt="V6 enwik8 Ablations, 12M Flagships, and Adaptive Early-Exit" width="100%"/>
</p>

---

### 2. Super-Additive `mHC × Loop` Synergy on Pure-Neural Hard Reasoning
On **3.6M pure-neural models** (zero static/episodic priors, zero chain-of-thought scratchpad tokens):

- **Symbolic Register Program Execution (`state_prog`)**:
  - `V5.1 Base (R=1)`: `18.2%` ID exact / `1.9%` OOD exact
  - `+mHC Only (R=1)`: `16.5%` ID exact / `1.8%` OOD exact
  - `+Loop Only (R=2)`: `60.4%` ID exact / `6.7%` OOD exact
  - **`V6 Reasoner (mHC + Loop R=2)`**: **`85.8%` ID exact (`4.7×`) / `11.1%` OOD exact (`5.8×`)** — `+25.4 pts` above the sum of individual modules, adding **zero extra `BitLinear` weights**!
  - **Zero-Shot Test-Time Extrapolation (`R=3`, unseen in training)**: Monotonically climbs further to **`86.3%` ID / `11.6%` OOD**, unlocked by our manifold-preserving convex `TopDownFeedbackBridge`.
- **MSB-First 5-Digit Carry Arithmetic (`carry_arith`)**: `mHC` (`K=4` doubly stochastic Birkhoff streams, `+0.02M` params) vaults uniform exact match from **`1.9% -> 99.1%`** (`100.0%` adversarial), while `Loop R=2` rescues unseen 6-digit OOD generalization (`0.1% -> 42.2%–43.8%` exact, `91.4%` byte acc).
- **Multi-Hop Associative Recall (`multihop`)**: Every model—including `1.12 MB` 1.58-bit `BitNet`—hits **`100.0%` 1-hop**, while `mHC` lifts 2-hop byte accuracy by **`+13.6 pts`** (`23.8% -> 37.4%`).

<p align="center">
  <img src="paper_arxiv/figures/fig4_hard_reasoning.png" alt="Hard Byte-Level Algorithmic Reasoning Benchmarks" width="100%"/>
</p>

---

### 3. Real Lossless `MTP-4` Speculative Decoding & Tier-2 `3L` UTF-8 Compression
- **Exact-Integer Factored `BitLinear` Eval Parity (`10,000×` Tighter)**: Computing `linear(x_int, w_tern) * (gamma / s)` eliminates floating-point non-associativity between $M=1$ and $M=4$ (`1.15e-3 -> 1.14e-7` parity error). Paired with batched `forward_verify_chunk()` and $O(1)$ episodic undo-rollback, strippable `MTP-4` delivers **100% bit-identical (`5/5` GPU+CPU)** greedy generation on `base_V6_Full_BitNet` with **`2.18×–2.25×` GPU** (`81.5%–84.7%` acceptance, `3.46–3.56 B/step`) and **`1.96×` CPU Ryzen Zen 5** wall-clock speedups.
- **Native C++20 AVX-512 Tier-2 `3L` Compression (`60/60` SHA-256 Bit-Exact Archives)**:
  - **1 KB short packets (5/5 public domains)**: 2-bit `epzip` sweeps `7-Zip PPMd-8`, `PPMd-16`, cold `zstd -19`, and 1.4 MB-dictionary `zstd -19` on all 5 domains (`1.172` vs. `4.398 PPMd-8` / `2.695 dict-zstd` on `enwik8`).
  - **256 KB long documents**: Disjoint long-range Order-`3L` ($W_{\text{long}}=64\,$KB, matching 3-byte UTF-8 Chinese characters) slashes 256 KB classical Chinese by **`-0.279` (12M) / `-0.284` (29M) / `-0.231 BPB` (`ZeroStatic` `3.765 -> 3.535`, beating `gzip -9` `3.675` with an English-only 3 MB table-free model!)**, while hitting **`1.257 BPB`** on `enwik8` (`42.3%` smaller than `PPMd-8`, `51.7%` smaller than `zstd -19`) and **`1.626 BPB`** on `CPython 3.12` (beating both cold and dictionary `zstd -19`).

<p align="center">
  <img src="paper_arxiv/figures/fig6_mtp4_and_ood.png" alt="MTP-4 Lossless Speculative Speedup and 5-Domain Public OOD" width="100%"/>
</p>
<p align="center">
  <img src="paper_arxiv/figures/fig7_tier2_3l_ac.png" alt="Native C++20 AVX-512 Tier-2 3L Lossless Compression" width="100%"/>
</p>

---

### 4. Hardware-Native CPU (`epzip`) & GPU (`Triton G2`) Co-Design

| Workload Regime | Optimal Backend | Measured Throughput | Speedup & Key Hardware Physics |
| :--- | :--- | ---: | :--- |
| Edge single-stream ($B=1$, 12M) | C++20 `epzip` (`AVX512_VNNI`) | **5,835 B/s** (`179 us/B`) | **5.31×** vs C++ FP32 (`50×–105×` vs PyTorch); 2.74 MB 2-bit weights 100% L3-resident |
| Edge single-stream ($B=1$, 28.5M) | C++20 `epzip` (`AVX512_VNNI`) | **3,233 B/s** (`348.5 GOPS`) | **10.14×** vs C++ FP32 (6.625 MB 2-bit in L3 vs. 114 MB FP32 spilling to DRAM) |
| Edge multi-stream (16 cores, 12M) | C++20 `epzip` (OpenMP 16T) | **44,988 B/s** | **9.35×** vs C++ FP32; avoids 16-core DRAM bandwidth wall |
| Batched GPU serving ($B=128$, 12M) | GPU `Triton G2` (`CUDA Graph + W2A8`) | **105,589 B/s** (`105.6 KB/s`) | **2.00×** vs CG-BF16 cuBLAS (**32.8×** vs Eager at $B=1$); `8.00×` HBM savings |
| Long-sequence training ($L\le 4096$) | GPU `Triton G2` (`SRAM Delta + STE`) | **75.7–78.9k tok/s** | **18.53×** pure Delta (`-67.6%` mem); **3.52×** full train (`-38%` VRAM; 28.5M fits in 2.61 GB) |

<p align="center">
  <img src="paper_arxiv/figures/fig3_gpu_triton.png" alt="GPU Triton G2 Acceptance Suite on RTX 5070 Blackwell" width="100%"/>
</p>

---

## Quick Start

### 1. Install Dependencies & Run Automated Causality / Parity Gates
```bash
pip install -r requirements.txt

# Verify zero future-gradient leakage (0.0), parallel-vs.-streaming parity,
# mHC doubly stochastic spectral norm (<= 1.001), MTP-4 rollback, and bit-exact AC:
python tests/test_v6.py
python tests/test_v51.py
python tests/test_v5.py
python tests/test_v4.py
```

### 2. Reproduce V6-Reasoner & V5.1 Iso-Token Scaling (Single 8 GB GPU)
```bash
# Track 1: Hard byte-level reasoning benchmarks (state_prog, carry_arith, multihop)
python run_v6_reasoning_bench.py --device cuda

# Track 2: Full-epoch 90 MB enwik8 V6 ablations, 12M flagships, early-exit, OOD & MTP-4
python run_v6_enwik8_suite.py --stage all --use-triton

# V5.1 3-scale iso-token scaling (5.5M -> 12M -> 28.5M) + external baselines
python run_v51_scaling_suite.py --stage all --use-triton

# Build 5 authentic public OOD evaluation corpora (enwik8, CPython, PG-19, SchemaStore, UTF-8 Chinese)
python build_public_ood.py
```

### 3. Build & Run Zero-Dependency Native C++20 `epzip` (CPU AVX2 / T-MAC / AVX-512)
```bash
# Compile standalone C++20 binary (GCC 13+ / Clang with AVX2 or AVX-512 & OpenMP)
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    epzip_cpp/epzip.cpp -o epzip_cpp/epzip

# Export a trained 1.58-bit PyTorch checkpoint -> true 2-bit .epzmodel binary
python epzip_cpp/export_epzip.py \
    --ckpt results/v51_scaling/part2_base12m/base_V51_ZeroStatic_BitNet_best.pt \
    --out  base_zerostatic.epzmodel

# Lossless bit-exact compression / decompression (supports Dual-Scale 64 KB + Tier-2 3L)
./epzip_cpp/epzip compress   base_zerostatic.epzmodel input.txt output.epz avx512 1
./epzip_cpp/epzip decompress base_zerostatic.epzmodel output.epz recovered.txt avx512 1

# Native CPU autoregressive byte generation & persistent-hippocampus interactive REPL
./epzip_cpp/epzip generate base_zerostatic.epzmodel "In computer science, " 512 0.8 32 avx512 42
./epzip_cpp/epzip repl     base_zerostatic.epzmodel 400 0.75 32 avx512
```

### 4. Run GPU `Triton G2` Kernels & 5-Gate Blackwell Acceptance
```bash
# Run full 5-gate GPU acceptance (SRAM Delta, 2-bit W2A8 INT8-TC, full training, CUDA Graphs)
python gpu_triton/verify_and_bench_gpu.py
```

### 5. Regenerate Technical Report Figures & Audit Package
```bash
python paper_arxiv/generate_arxiv_figures.py
python paper_arxiv/verify_and_package.py
```

---

## Repository Structure

```text
ep-bitnet/
├── src/
│   ├── bitlinear.py            # Single-Norm STE 1.58-bit BitLinear & exact-integer eval factorization
│   ├── hippocampus.py          # SurpriseGatedDeltaMixer (O(1) Delta fast weights) & Dual-Scale OnlineEpisodicPrior
│   ├── v6_reasoner.py          # SurpriseManifoldHC (Birkhoff mHC), TopDownFeedbackBridge, Loop R, MTP-4 & Early-Exit
│   ├── prior.py                # 1.41 MB Order-1-backed Top-12 CompactByteNgramPrior + 2-fold OOF builder
│   ├── backbone.py             # Chunkwise Gated Linear SSM, RoPE Transformer & Gated DeltaNet baselines
│   ├── model.py                # Unified EPBitNetModel (V1-V6), Asymmetric OOD Log-Opinion Pool & O(1) forward_step
│   ├── train.py                # Auto BF16-AMP trainer, Triton integration, full-5MB eval & RNG-exact resume
│   ├── compress.py             # Bit-exact 32-bit streaming Arithmetic Coder
│   ├── chunking.py             # Strictly causal entropy/fixed byte patcher (V1)
│   └── data.py                 # enwik8 downloader & deterministic byte batching
├── epzip_cpp/                  # Zero-dependency C++20 2-bit engine (AVX512_VNNI, AVX2, T-MAC LUT, EPZ2 + 3L)
├── gpu_triton/                 # Blackwell Triton G2 suite (SRAM Delta fwd/bwd, 2-bit W2A8 INT8-TC, CUDA Graphs)
├── tests/                      # Automated causality, parity, mHC spectral-norm, MTP-4 & bit-exact AC unit tests
├── paper_arxiv/
│   ├── EP_BitNet_Technical_Report.pdf  # Compiled 18-page full-stack technical report (0 LaTeX warnings)
│   ├── main.tex                        # Self-contained LaTeX source (28 citations, 9 tables, 7 vector PDFs)
│   ├── figures/                        # Publication-grade vector PDF + 300-DPI PNG figures
│   ├── generate_arxiv_figures.py       # Reproducible figure generator directly from raw JSON logs
│   └── verify_and_package.py           # Automated LaTeX/metric verifier & clean arXiv bundle packager
├── paper/                      # Archived V4 technical report & figures (tag: v4-report)
├── results/                    # Master reports & raw JSON benchmark logs across V4, V5, V5.1, V6, CPU & GPU
├── run_v6_reasoning_bench.py   # Track 1 hard reasoning benchmark runner
├── run_v6_enwik8_suite.py      # Track 2 enwik8 V6 ablation, 12M flagship, OOD & MTP-4 runner
├── run_v51_scaling_suite.py    # V5.1 3-scale iso-token scaling & external baseline suite
├── build_public_ood.py         # Public 5-domain OOD corpus builder
├── LICENSE                     # MIT License
└── requirements.txt
```

---

## Honest Scope & Current Boundaries

We explicitly document current empirical boundaries (Section 6 of the [Technical Report](paper_arxiv/EP_BitNet_Technical_Report.pdf)):
- **Scale & Pretraining Scope**: All models are `3.6M–28.5M` English-Wikipedia base byte models trained for `98.3 MB` (`1.09 epochs`) on a single 8 GB laptop GPU. Scaling to `100M–1B+` parameters and multi-billion-byte multilingual corpora is natural future work.
- **Tiny-Scale Ternary Symbolic Capacity**: At `3.6M` (`1.12 MB`), 1.58-bit `V6_Pure_Reasoner_R2_BitNet` matches BF16 on 1-hop (`100.0%`) and hits `84.5%` on adversarial carries, but trails BF16 on deep mod-10 symbolic program execution (`9.0%` vs. `85.8%`).
- **`MTP-4` Scope**: `MTP-4` accelerates autoregressive generation (`1.96×–2.25×` lossless) and strips cleanly to `0 MB` for compression; sequential arithmetic decoding remains inherently byte-serial. On `V6_ZeroStatic_BitNet`, near-tied logits across FP32 non-quantized `EntropyFiLM/mHC` layers can rarely cross a discontinuous `round(k.5)` tie under batched GEMM vs. GEMV; deterministic GEMV verification or quantized routers eliminate this edge case.
- **Stateful SSM Early-Exit Staleness & Native Engine Parity**: Zero-retraining true streaming early-exit (`skip_deep_b1=True`) leaves Loop 1's `conv1d`/Delta state stale across skipped bytes (`+0.0150`–`+0.0171` BPB vs. post-hoc dense-state masking), requiring skip-aware training or FFN-only skipping. Additionally, C++20 `epzip` (`EPZ2 + 3L`) and GPU `Triton G2` currently deploy the V5/V5.1 CLS core (`R=1`), while V6's `MTP-4` speedups were measured in PyTorch eager mode (`21–105 B/s`) and `.epzmodel` files currently store non-`BitLinear` layers in FP32 (`4.35–10.67 MB` on disk vs. `2.98–7.97 MB` BF16+2-bit accounting); porting V6 into C++/CUDA Graphs and FP16 non-`BitLinear` export is planned next.

---

## Citation

If you find EP-BitNet, the C++20 `epzip` 2-bit SIMD codec, or the Blackwell `Triton G2` kernels useful in your research or engineering, please cite:

```bibtex
@misc{yin2026epbitnet,
  title         = {EP-BitNet: A 3.35 MB 1.58-Bit Complementary-Learning-Systems Byte Language Model with Recurrent Latent Reasoning, Speculative Decoding, and Native AVX-512 / Triton Co-Design},
  author        = {Minghao Yin},
  year          = {2026},
  month         = dec,
  publisher     = {Zenodo},
  version       = {v6.0},
  doi           = {10.5281/zenodo.25055814},
  url           = {https://doi.org/10.5281/zenodo.25055814},
  note          = {Technical Report, University of Electronic Science and Technology of China (UESTC). Code: https://github.com/sillf3/ep-bitnet}
}
```

## License

This project is released under the [MIT License](LICENSE).
