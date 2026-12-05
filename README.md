# EP-BitNet: Entropy-Modulated 1.58-Bit Linear State-Space Byte Language Models

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Tokenizer-Free](https://img.shields.io/badge/Vocab-256%20Bytes%20(Tokenizer--Free)-blue.svg)](#)
[![Causality Tested](https://img.shields.io/badge/Causality%20Test-16%2F16%20Configs%20(0.0%20Future%20Grad)-brightgreen.svg)](tests/test_causality.py)

**EP-BitNet** is a tokenizer-free, constant-memory ($O(1)$ inference state) byte-level sequence architecture that deeply couples a **zero-FLOP 2-fold Out-of-Fold (OOF) statistical source prior** with a **1.58-bit ternary Gated Linear State-Space (SSM)** backbone.

> 📄 **Technical Report (LaTeX / Overleaf-ready)**: [`paper/main.tex`](paper/main.tex) | [`paper/EP_BitNet_Overleaf.zip`](paper/EP_BitNet_Overleaf.zip)  
> 📓 **One-Click Google Colab Suite**: [`EP_BitNet_Paper_Colab_AllInOne.ipynb`](EP_BitNet_Paper_Colab_AllInOne.ipynb)

---

## ✨ Key Highlights

1. **Solving Prior Gradient Shadowing ($O(1)$ Linear-SSM Beats RoPE Transformer):**  
   We identify *Prior Gradient Shadowing* during end-to-end neural-statistical co-training—where naive prior fusion causes strong backbones to rely on early statistical crutches ($\lambda \to 0.89$) and underperform prior-free models. Combining **2-Fold OOF priors**, **50% Prior-Dropout**, and an **Auxiliary Pure-Neural Loss** completely resolves shadowing: our full-precision `V3E` ($O(1)$ state) reaches **1.4278 Test BPB (1.4358 Val BPB)** on standard 90\,MB `enwik8` (5\,MB Val / 5\,MB Test), surpassing both a parameter-matched RoPE Transformer (**1.4321** / **1.4531**) and pure Linear-SSM (**1.4500** / **1.4521**).
2. **Strictly Causal Entropy-MoD (-31% Compute, +29% L4 Speedup, Zero Future Leakage):**  
   Uses zero-FLOP statistical surprise $S_t$ and predictive entropy $H_{t+1}$ for strictly causal per-byte depth skipping—eliminating the $+0.16$\,BPB cross-chunk delay of hard byte patching and cutting **30.9%--34.8%** active compute with identical train/inference causality (`future_grad == 0.0`).
3. **3.03\,MB Ultra-Lightweight 1.58-Bit Model & Positive Scaling:**  
   Packing ternary `BitLinear` weights (`{-1, 0, +1}`) shrinks model size **$7.2\times$--$8.2\times$** (`22.8 MB -> 3.03 MB` at 12\,M; `53.6 MB -> 6.53 MB` at 28\,M) for only `+0.034`--`+0.035` Test BPB. At 28\,M (`large`), our **6.53\,MB** `V3C` (**1.4466 Test BPB**, 65.2% compute) outperforms full-precision 12\,M `B1_LinearSSM` (22.4\,MB, 1.4500 BPB) at $3.4\times$ smaller size.
4. **End-to-End 32-Bit Exact Lossless Compression (3.8×–4.3× Better Than `gzip`/`lzma`/`bzip2`):**  
   Paired with our bit-exact 32-bit integer arithmetic coder ([`src/compress.py`](src/compress.py)), the **3.03\,MB** `V3C` compresses a held-out 1,024-byte `enwik8` test packet to **162 bytes (1.2656 BPB)** with verified 100% lossless reconstruction—vs. `gzip` (620\,B), `lzma` (672\,B), and `bzip2` (699\,B).

---

## 📊 Experimental Results (Full 90\,MB `enwik8`, Standard 5\,MB Val / 5\,MB Test)

### 1. Main Benchmark (`base` ~11.9\,M Params, 3,000 Steps, NVIDIA L4 BF16)

> Standalone zero-parameter 0..4-gram Witten-Bell statistical prior: **Val BPB = `2.2089`** | **Test BPB = `2.2081`**

| Model Variant | Params (M) | Packed Size (MB) | Active Compute | Val BPB (5\,MB) ↓ | Test BPB (5\,MB) ↓ | Eval kB/s ↑ | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_Transformer` (RoPE, $O(N^2)$) | 11.48 | 21.90 | 100.0% | 1.4531 | 1.4321 | **596.6** | 2059 |
| `B1_LinearSSM` ($O(1)$ state) | 11.74 | 22.40 | 100.0% | 1.4521 | 1.4500 | 263.6 | 2898 |
| `F0_EPBitNet` (V1 hard chunk, 1.58b) | 11.54 | **2.76** | 31.3% | 1.7312 | 1.7264 | 236.6 | 8185 |
| `V2B_EntropyMoD` (V2 crutch, 1.58b) | 11.95 | 3.03 | 69.1% | 1.5616 | 1.5637 | 165.5 | 7974 |
| `V3B_EntropyMoD_NoCrutch` (1.58b) | 11.94 | 3.00 | 69.1% | 1.5536 | 1.5491 | 166.5 | 7965 |
| **`V3C_PriorDropAux_BitNet`** (1.58b) | 11.95 | **3.03** | **69.1%** | **1.5258** | **1.5158** | 165.6 | 7967 |
| `V3D_PriorDropAux_BF16` (MoD) | 11.93 | 22.75 | **69.1%** | 1.4790 | 1.4808 | **295.2** | 5608 |
| **`V3E_FlatPriorDropAux_BF16`** | 11.91 | 22.73 | 100.0% | **1.4358** | **1.4278** | 228.3 | 5756 |

![Gradient Shadowing and Prior Gate Trajectory](paper/figures/fig1_gradient_shadowing.jpg)

### 2. Multi-Seed Significance (3 Seeds) & 28\,M Large-Scale Scaling

| Experiment | Model | Params (M) | Packed Size (MB) | Active Compute | Val BPB ↓ | Test BPB ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **3 Seeds** (2,000 steps) | `B0_Transformer` | 11.48 | 21.90 | 100.0% | 1.5011 ± 0.0012 | 1.4773 ± 0.0011 |
| **3 Seeds** (2,000 steps) | `B1_LinearSSM` | 11.74 | 22.40 | 100.0% | 1.5184 ± 0.0040 | 1.5192 ± 0.0038 |
| **3 Seeds** (2,000 steps) | **`V3C_PriorDropAux_BitNet`** | 11.95 | **3.03** | **69.1%** | 1.5916 ± 0.0062 | 1.5869 ± 0.0068 |
| **3 Seeds** (2,000 steps) | `V3D_PriorDropAux_BF16` | 11.93 | 22.75 | **69.1%** | 1.5391 ± 0.0037 | 1.5402 ± 0.0050 |
| **Large** (3,000 steps) | `B0_Transformer` | 26.75 | 51.02 | 100.0% | 1.3930 | 1.3725 |
| **Large** (3,000 steps) | `B1_LinearSSM` | 27.75 | 52.93 | 100.0% | 1.4002 | 1.3949 |
| **Large** (3,000 steps) | **`V3C_PriorDropAux_BitNet`** | 28.11 | **6.53** | **65.2%** | **1.4547** | **1.4466** |
| **Large** (3,000 steps) | `V3D_PriorDropAux_BF16` | 28.07 | 53.53 | **65.2%** | **1.4137** | **1.4129** |

![Pareto Frontiers](paper/figures/fig2_pareto_frontier.png)

### 3. Interpretable Byte-Level Causal Entropy-MoD Routing

Without any subword tokenizer or routing supervision, Causal Entropy-MoD routes only **42.6%** of bytes to the deep 6-layer path—automatically skipping repetitive XML markup (`title>`, `/title>`) and predictable word suffixes at Depth 2 while focusing compute on structural openers and word roots:

![Causal Entropy-MoD Byte Routing Heatmap](paper/figures/fig3_entropy_mod_heatmap.png)

### 4. Bit-Exact 32-Bit Arithmetic Lossless Compression (1,024-Byte `enwik8` Test Packet)

| Compressor | Compressed Size | Achieved BPB ↓ | Compression Ratio | Bit-Exact Lossless |
| :--- | ---: | ---: | ---: | :---: |
| Raw Input (`enwik8` test) | 1,024 bytes | 8.0000 | 1.00× | — |
| `bzip2` (level 9) | 699 bytes | 5.4609 | 1.46× | ✅ |
| `lzma / 7z` (preset 9) | 672 bytes | 5.2500 | 1.52× | ✅ |
| `gzip / zlib` (level 9) | 620 bytes | 4.8438 | 1.65× | ✅ |
| **`EP-BitNet V3C` (3.03\,MB)** | **162 bytes** | **1.2656** | **6.32×** | ✅ **Verified** |

---

## 🚀 Quick Start

All modules are **100% pure PyTorch + NumPy** (no custom CUDA extensions required) and auto-adapt precision (`BF16` on L4/A100/RTX 50xx, `FP16 + GradScaler` on Colab Free T4).

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Causality & $O(1)$ Recurrence Equivalence (All 16 Configs)
```bash
python tests/test_causality.py
```

### 3. Run Main 90\,MB `enwik8` Benchmark (Auto-Downloads Dataset & Supports `--resume`)
```bash
python run_ablation.py \
  --runs B0_Transformer B1_LinearSSM F0_EPBitNet V2B_EntropyMoD \
         V3B_EntropyMoD_NoCrutch V3C_PriorDropAux_BitNet V3D_PriorDropAux_BF16 V3E_FlatPriorDropAux_BF16 \
  --scale base --train-mb 90 --val-mb 5 --test-mb 5 \
  --steps 3000 --batch-size 32 --grad-accum 2 --seq-len 512 \
  --eval-every 500 --eval-batches 0 --save-every 500 --resume --amp auto \
  --seeds 42 --tag paper_90m_base
```

### 4. Run Bit-Exact Lossless Compression Benchmark
```bash
python src/compress.py \
  --ckpt results/paper_90m_base/V3C_PriorDropAux_BitNet_best.pt \
  --prior data/prior_cache/prior_enwik8_90m_full.pt \
  --input-file data/enwik8 --offset 95000000 --num-bytes 1024 --ctx-window 256
```

### 5. Generate Publication Figures & LaTeX Table
```bash
python plot_paper_figures.py \
  --result-dirs results/paper_90m_base \
  --prior data/prior_cache/prior_enwik8_90m_full.pt \
  --out-dir results/paper_figures
```

---

## 📁 Repository Structure

```text
ep_bitnet_exp/
├── src/
│   ├── prior.py            # GPU-resident 0..4-gram Witten-Bell prior & 2-fold OOF builder
│   ├── bitlinear.py        # Memory-efficient custom STE 1.58-bit BitLinear & RMSNorm
│   ├── chunking.py         # Strictly causal horizontal entropy/fixed byte patcher (V1)
│   ├── backbone.py         # Exact chunkwise parallel Gated Linear SSM, EntropyFiLM & RoPE Transformer
│   ├── model.py            # Unified EPBitNetModel covering all 16 configs + Causal Entropy-MoD
│   ├── train.py            # Auto FP16/BF16 trainer, checkpointing/resume, Prior-Dropout & Aux Loss
│   ├── compress.py         # Bit-exact 32-bit integer Arithmetic Encoder/Decoder benchmark
│   └── data.py             # enwik8 downloader and deterministic byte batching
├── tests/
│   └── test_causality.py   # Autograd zero-future-grad test & chunkwise-vs-recurrent unit test
├── paper/
│   ├── main.tex            # Complete publication-grade LaTeX technical report
│   ├── figures/            # 300 DPI paper figures (fig1, fig2, fig3)
│   └── EP_BitNet_Overleaf.zip # Ready-to-upload Overleaf archive
├── run_ablation.py         # Main CLI experiment runner (multi-seed, multi-scale, auto-resume)
├── plot_paper_figures.py   # High-DPI figure & Booktabs LaTeX table generator
├── EP_BitNet_Paper_Colab_AllInOne.ipynb # Self-contained Google Colab notebook
└── requirements.txt
```
