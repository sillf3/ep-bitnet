# EP-BitNet v4: Compact Entropy-Modulated 1.58-Bit Byte Language Models

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Tokenizer-Free](https://img.shields.io/badge/Vocab-256%20Bytes%20(Tokenizer--Free)-blue.svg)](#)
[![Causality Tested](https://img.shields.io/badge/Causality%20%26%20O(1)%20Step-All%20V1--V4%20Configs%20(0.0%20Leak)-brightgreen.svg)](tests/test_v4.py)
[![Total Size](https://img.shields.io/badge/12M%201.58b%20Total%20Deployed-4.41%20MB%20(Incl.%20Prior)-red.svg)](#)

**EP-BitNet v4** is a tokenizer-free, constant-memory ($O(1)$ inference state) byte-level sequence architecture coupling an **ultra-compact 1.41\,MB Order-1-backed sparse 2-fold OOF statistical prior** ($41\times$ smaller than dense FP16 tables) with a **single-norm 1.58-bit Gated Linear State-Space (SSM)** backbone, **strictly causal Entropy-MoD**, and **Universal Anti-Shadowing Prior Fusion**.

> 📄 **Technical Report v4 (LaTeX / Overleaf-ready)**: [`paper/main.tex`](paper/main.tex) | [`paper/EP_BitNet_Overleaf.zip`](paper/EP_BitNet_Overleaf.zip)  
> 📋 **Full V4 Master Experiment Report & Raw JSON Logs**: [`results/V4_MASTER_REPORT.md`](results/V4_MASTER_REPORT.md)  
> 🏷️ **V3 Archive Tag**: `v3-report` (previous Colab L4 3,000-step + 28\,M scaling snapshot preserved cleanly)

---

## ✨ What's New in V4 (Systematic Resolution of Every Deployment & Evaluation Gap)

1. **$41\times$ Prior Table Compression (`57.73 MB → 1.41 MB`) & Honest Total Deployed Accounting:**  
   Replaces dense `(R, 256)` FP16 tables with **Order-1-backed sparse Top-12 `uint8` quantization** (`CompactByteNgramPrior`, exact $\sum P \equiv 1$ within `0.0001`, zero `step()` error). Counting **both** 1.58-bit neural weights (`3.00 MB`) **and** the entire prior table (`1.41 MB`), our 12\,M flagship `V4_MoD_NoDeltaT_BitNet` deploys in just **`4.41 MB` total** ($5.0\times$ smaller than 21.9\,MB RoPE Transformer).
2. **Universal Anti-Shadowing Prior Fusion (Improves BOTH RoPE Transformer & Linear-SSM):**  
   Single-factor ablations prove naive prior fusion (`NaiveCrutch`, $\lambda \to 0.959 \to 0.856$) degrades below prior-free baselines (`+0.016 BPB`), while **either** `Auxiliary Pure-Neural Loss` or `Prior-Dropout` independently breaks the crutch. Crucially, the exact same 1.41\,MB Anti-Shadowing Prior boosts standard RoPE Transformers by **`-0.1000 Test BPB`** across 3 seeds at 5\,M (`1.7594 → 1.6594`) and **`-0.0502 Test BPB`** at 12\,M (`1.5924 → 1.5422`), while boosting Linear-SSM by **`-0.0215 Test BPB`** ($7\times$ above seed noise `±0.0031`).
3. **Single-RMSNorm `BitLinear` (`-58.9%` VRAM) & Controlled Routing Findings:**  
   Eliminating redundant internal `RMSNorm` after block-level `EntropyFiLM` slashes 12\,M BitNet training peak VRAM from **`7,967 MB → 3,277 MB`**. At matched 65.0% vs. 65.4% compute, Causal Entropy-MoD crushes `Random-MoD` by **`-0.0541 Test BPB`** (`1.7402` vs. `1.7943`). We also candidly report that under short training budgets at 5\,M--12\,M scale, an Iso-FLOP 4-layer dense model (`V4_Dense4L_BF16`, `1.6365`) still edges out 6-layer conditional skipping (`1.6528`).
4. **True $O(1)$ `forward_step` Streaming (`250×` Smaller State at 16\,KB) & Fair `zstd --train` Compression:**  
   Exact step-by-step `forward_step` inference matches parallel `forward` within `3.8e-6` and holds inference state constant at **`0.576 MB`** up to `L = 16,384` bytes (vs. `144.0 MB` Transformer KV-cache), while Entropy-MoD cuts streaming latency by `26%`. Across **20 uniformly spaced 1\,KB test packets** and an **8\,KB contiguous stream** (100% bit-exact verified), our **4.41\,MB total-size** model averages **`228.1 B` (`1.7824 ± 0.4310 BPB`)**—beating **`zstd -19` with a 1.4\,MB dictionary trained on the identical 90\,MB corpus** (`332.2 B`, `2.5957 BPB`) by **31.3%** and standalone 1.41\,MB prior coding (`323.5 B`, `2.5277 BPB`) by **29.5%**.

---

## 📊 Experimental Results (Full 90\,MB `enwik8`, Complete 5\,MB Val / 5\,MB Test)

### 1. Universal Anti-Shadowing & Single-Factor Ablation (`small6` ~5.1\,M, RTX 5070 BF16)

![Anti-Shadowing and Gate Dynamics](paper/figures_v4/fig1_v4_anti_shadowing.png)

| Variant (`small6`, 1,600 steps) | Params (M) | Neural (MB) | Prior (MB) | **Total (MB)** | Active (Pad %) | Test BPB (s42) ↓ | 3-Seed Test BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | 5.10 | 9.73 | 0.00 | 9.72 | 100% | 1.7875 | 1.7594 ± 0.0348 |
| **`V4_B0_Plus_AntiShadow`** | 5.21 | 9.94 | 1.41 | 11.35 | 100% | **1.6327** | **1.6594 ± 0.0439** |
| `V4_B1_LinearSSM` | 5.36 | 10.23 | 0.00 | 10.23 | 100% | 1.7382 | 1.7355 ± 0.0023 |
| **`V4_Flat_BF16`** | 5.48 | 10.45 | 1.41 | 11.86 | 100% | **1.7126** | **1.7140 ± 0.0031** |
| `V4_MoD_NoDeltaT_BF16` | 5.49 | 10.47 | 1.41 | 11.88 | 65.0% (73.5%) | 1.7402 | 1.7418 ± 0.0011 |
| `V4_MoD_BF16` (mult. $\Delta t$) | 5.49 | 10.47 | 1.41 | 11.88 | 65.0% (73.5%) | 1.7482 | — |
| `V4_RandomMoD_BF16` | 5.49 | 10.47 | 1.41 | 11.88 | 65.4% (65.4%) | 1.7943 | — |
| `V4_Dense4L_BF16` (Iso-FLOP) | 3.70 | 7.06 | 1.41 | 8.46 | 100% (4L) | 1.7326 | — |
| **`V4_MoD_NoDeltaT_BitNet`** | 5.49 | **1.53** | 1.41 | **2.93** | 65.0% (73.5%) | 1.8225 | — |
| `V4_Abl_NaiveCrutch` ($b_0{=}0,p{=}0,\alpha{=}0$) | 5.48 | 10.45 | 1.41 | 11.86 | 100% | 1.7542 | — |
| `V4_Abl_NoPriorDrop` (Aux only) | 5.48 | 10.45 | 1.41 | 11.86 | 100% | **1.7097** | — |
| `V4_Abl_NoAuxLoss` (Drop only) | 5.48 | 10.45 | 1.41 | 11.86 | 100% | 1.7129 | — |
| `V4_Abl_FiLMOnly` (no logit prior) | 5.47 | 10.44 | 1.41 | 11.84 | 100% | 1.7240 | — |

### 2. Prior Compression Sweep ($41\times$) & Base (~12\,M) Total-Size Comparison

![Prior Compression and Base Total Size](paper/figures_v4/fig2_v4_total_pareto.png)

| Variant (`base` ~12\,M, 2,000 steps) | Neural (MB) | Prior (MB) | **Total (MB)** | Active % | Full Val BPB ↓ | Full Test BPB ↓ | Eval kB/s ↑ | VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | 21.90 | 0.00 | 21.90 | 100% | 1.6148 | 1.5924 | **565.8** | 1355 |
| **`V4_B0_Plus_AntiShadow`** | 22.23 | 1.41 | 23.63 | 100% | **1.5728** | **1.5422** | 386.2 | 1587 |
| `V4_B1_LinearSSM` | 22.40 | 0.00 | 22.40 | 100% | 1.6313 | 1.6282 | 243.5 | 2689 |
| `V4_Flat_BF16` | 22.73 | 1.41 | 24.13 | 100% | 1.6290 | 1.6240 | 204.0 | 2918 |
| `V4_Dense4L_BF16` (8.0\,M) | 15.28 | 1.41 | 16.69 | 100% (4L) | 1.6410 | 1.6365 | 283.4 | 1983 |
| `V4_MoD_NoDeltaT_BF16` | 22.75 | 1.41 | 24.16 | 65.0% | 1.6560 | 1.6528 | 238.3 | 2837 |
| **`V4_MoD_NoDeltaT_BitNet`** | **3.00** | **1.41** | **4.41** | **65.0%** | 1.7103 | 1.7009 | 149.1 | **3277** |

### 3. Real `enwik8` Test Routing Interpretability (Zero Synthetic Spikes)

![Real enwik8 Causal Entropy-MoD Routing](paper/figures_v4/fig3_v4_entropy_mod_real.png)

### 4. True $O(1)$ Long-Context Streaming (`16K`) & Fair Multi-Packet Lossless Compression (vs. `zstd --train`)

![Long-Context Memory and Fair Multi-Packet Compression](paper/figures_v4/fig4_v4_longctx_and_compression.png)

| Codec (100% Bit-Exact Verified) | Total Deployed | 20×1\,KB Mean Bytes | 20×1\,KB BPB (mean ± std) ↓ | 8\,KB Stream BPB ↓ |
| :--- | ---: | ---: | ---: | ---: |
| `gzip -9` / `bzip2 -9` / `lzma -9` (cold) | — | 491–581\,B | 3.84 – 4.54 | 3.65 – 3.78 |
| `zstd -19` (110\,KB 90\,M dict) | 0.11\,MB | 357.8\,B | 2.7949 ± 0.6061 | 2.9160 |
| **`zstd -19` (1.4\,MB 90\,M dict)** | **1.40\,MB** | 332.2\,B | 2.5957 ± 0.5353 | 2.6094 |
| **`Pure_Compact_Prior` + 32b AC** | **1.41\,MB** | 323.5\,B | 2.5277 ± 0.5615 | 2.3828 |
| **`V4_MoD_NoDeltaT_BitNet` + AC** | **4.41\,MB** | **228.1\,B** | **1.7824 ± 0.4310** | **1.7559** |
| `V4_B1_LinearSSM` + AC (continuous $O(1)$) | 22.40\,MB | 218.2\,B | 1.7051 ± 0.4643 | **1.6953** |
| `V4_B0_Transformer` + AC (512-cap) | 21.90\,MB | 213.1\,B | 1.6645 ± 0.4255 | 1.7246 |
| **`V4_B0_Plus_AntiShadow` + AC** | 23.63\,MB | **202.0\,B** | **1.5777 ± 0.3984** | **1.6680** |

---

## 🚀 Quick Start (Reproduce All V4 Results on a Single 8\,GB GPU)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify causality (0.0 future grad), O(1) forward_step equivalence, and bit-exact streaming AC
python tests/test_v4.py

# 3. Prior compression sweep (0.45 MB -> 57.7 MB) & OOF calibration
python run_v4_prior_sweep.py

# 4. Run full V4 controlled experiments (auto-downloads enwik8, supports --resume)
python run_v4_suite.py --stage all --steps 1600 --small-bs 32 --small-ga 1 --base-steps 2000 --base-bs 16 --base-ga 2 --eval-batches 0 --resume

# 5. Long-context O(1) vs KV-Cache streaming benchmark (512 -> 16,384 bytes)
python run_v4_longctx_bench.py

# 6. Fair 20x1KB + 8KB lossless compression benchmark vs zstd --train
python run_v4_compression_bench.py --ckpt-dir results/v4_base_flagship --prior data/prior_cache/prior_enwik8_90m_compact_o1backed_k8192_16384_16384_top12_full.pt

# 7. Regenerate all 4 lossless PNG + vector PDF figures
python plot_v4_figures.py
```

---

## 📁 Repository Structure

```text
ep-bitnet/
├── src/
│   ├── prior.py            # V4 CompactByteNgramPrior (1.41 MB Order-1-backed Top-12) + 2-fold OOF builder
│   ├── bitlinear.py        # Memory-efficient custom STE 1.58-bit BitLinear & RMSNorm
│   ├── backbone.py         # Chunkwise Gated Linear SSM, single_norm fix, forward_step O(1) & RoPE KV-cache
│   ├── model.py            # Unified EPBitNetModel (V1-V4, Entropy-MoD, Random-MoD, B0+AntiShadow, forward_step)
│   ├── train.py            # Auto AMP trainer, consistent full-5MB val selection, full RNG resume, transparent LR
│   ├── compress.py         # Bit-exact 32-bit Arithmetic Coder powered by O(1) forward_step
│   ├── chunking.py         # Strictly causal horizontal entropy/fixed byte patcher (V1)
│   └── data.py             # enwik8 downloader & deterministic byte batching
├── tests/
│   ├── test_v4.py          # V4 causality, gradient coverage, forward_step equivalence & streaming AC tests
│   └── test_causality.py   # V1-V3 causality & chunkwise equivalence tests
├── results/
│   ├── V4_MASTER_REPORT.md # Consolidated V4 tables & reviewer-response summary
│   ├── v4_prior_sweep/     # Raw JSON for 0.45 MB .. 57.73 MB prior sweep
│   ├── v4_small6_main/     # All 15 controlled small6 JSON logs & summary
│   ├── v4_small6_seeds/    # 3-seed significance JSON logs & summary
│   ├── v4_base_flagship/   # All 7 base (~12M) JSON logs & summary
│   ├── v4_compression/     # Fair 20x1KB + 8KB lossless compression vs zstd --train
│   └── v4_longctx/         # 512..16,384 O(1) vs KV-Cache streaming JSON logs
├── paper/
│   ├── main.tex            # Complete V4 technical report (LaTeX)
│   ├── figures_v4/         # 4 spotless 300-DPI PNG + vector PDF V4 figures
│   └── EP_BitNet_Overleaf.zip # Ready-to-upload Overleaf archive
├── run_v4_prior_sweep.py
├── run_v4_suite.py
├── run_v4_compression_bench.py
├── run_v4_longctx_bench.py
├── plot_v4_figures.py
└── requirements.txt
```
