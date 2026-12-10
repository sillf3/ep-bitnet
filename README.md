# EP-BitNet v6-Reasoner — Surprise-mHC, Shared-Weight Recurrent Reasoning, MTP-4 Speculative Byte Generation & Tier-2 `3L` Hippocampus (`v6-reasoner` Branch)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![V6 Reasoner](https://img.shields.io/badge/V6%2012M%20BF16-1.3526%20(L2048:%201.3203)-2563EB.svg)](results/V6_REASONER_MASTER_REPORT.md)
[![V6 ZeroStatic](https://img.shields.io/badge/3.35%20MB%20ZeroStatic-1.4087%20(Python%20OOD:%201.99)-16A34A.svg)](results/V6_REASONER_MASTER_REPORT.md)
[![MTP-4 Spec Decode](https://img.shields.io/badge/MTP--4%20Lossless%20Gen-2.25x%20GPU%20%7C%201.96x%20CPU-7C3AED.svg)](results/V6_REASONER_MASTER_REPORT.md)
[![Causality Tested](https://img.shields.io/badge/Causality%20%26%20O(1)%20Step-All%20V1--V6%20(0.0%20Leak)-brightgreen.svg)](tests/test_v6.py)

> **Branch Note:** This is the **`v6-reasoner`** research branch (**Surprise-Modulated Manifold-Constrained Hyper-Connections (`mHC`) + Manifold-Preserving Shared-Weight Recurrent Reasoning Loops (`R=2`, 0 extra BitLinear weights) + Lossless Sequential Byte `MTP-4` Speculative Generation + C++20 AVX-512 Tier-2 `3L` UTF-8 Chinese Hippocampus**). Published V4 remains untouched on `main`, V5 on `v5-hippocampus`, and V5.1 on `v5.1-scaling`.
>
> 🧠 **V6-Reasoner Master Report**: [`results/V6_REASONER_MASTER_REPORT.md`](results/V6_REASONER_MASTER_REPORT.md)  
> 🌟 **V5.1 Scaling & Dual-Scale Master Report**: [`results/V51_SCALING_MASTER_REPORT.md`](results/V51_SCALING_MASTER_REPORT.md)  
> 📋 **V5 Hippocampus Master Report**: [`results/V5_MASTER_REPORT.md`](results/V5_MASTER_REPORT.md)  
> ⚡ **Native C++20 CPU Engine (`epzip` EPZ2 + `3L`)**: [`epzip_cpp/README.md`](epzip_cpp/README.md) | 🔥 **GPU Triton G2 (`gpu_triton`)**: [`gpu_triton/README.md`](gpu_triton/README.md)

## 🧠 V6-Reasoner Headline Breakthroughs

1. **Super-Additive `mHC × Loop R=2` Synergy on Hard Byte-Level Reasoning (`Track 1`, 3.6M Pure Neural, Zero Priors):**
   - On **Symbolic Register Program Execution (`state_prog`)**, `V5.1 Base (R=1)` reaches `18.2%` ID / `1.9%` OOD exact match, `+mHC (R=1)` `16.5%`, `+Loop (R=2)` `60.4%`, and **`V6 Reasoner (mHC + Loop R=2)` surges to `85.8%` ID exact (`4.7×`) / `11.1%` OOD exact (`5.8×`)**, climbing monotonically on zero-shot test-time extrapolation **`R=3: 86.3%` ID / `11.6%` OOD** — with **zero extra BitLinear weights**!
   - On **Zero-Shortcut MSB-First 5-Digit Carry Arithmetic**, `mHC` (`K=4` doubly-stochastic Birkhoff streams, `+0.02M` params) vaults uniform exact match from **`1.9% → 99.1%` (`100.0%` adversarial)**, while `Loop R=2` rescues 6-digit OOD generalization (`0.1% → 42.2%–43.8%` exact).
2. **Full-Epoch Iso-Token `enwik8` Breakthrough (`Track 2`, 98.3M B = 1.09 Epochs, Full 5 MB Test) & Adaptive Early-Exit:**
   - **Controlled `small6` (5.5M)**: `V5.1 BF16 (1.4310)` → `+mHC (1.4235, -0.0075)` → **`+mHC+LoopR2 (1.4176, -0.0134)`**; 1.58-bit `V5.1 (1.5156)` → **`V6 BitNet (1.5023, -0.0133)`** (identical gain, zero quantization tax!).
   - **`base` (12M) Flagships**: **`V6_Full_BF16`** hits **`1.3526`** (`-0.0195 BPB` vs V5.1 `1.3721`, **`1.3203`** @ `L=2048`), **`V6_Full_BitNet`** (`4.79 MB` stripped) hits **`1.4136`** (`-0.0219 BPB`, **`1.3799`** @ `L=2048`), and **table-free `3.35 MB` `V6_ZeroStatic_BitNet`** hits **`1.4087`** (`-0.0256 BPB` vs V5.1, beating `22.58 MB` BF16 `12M Gated DeltaNet` `1.4312` at **`6.7×` smaller size**) and **`1.3738`** @ `L=2048` (**beating `53.68 MB` `28.5M Gated DeltaNet` `1.3763` at `16.0×` smaller size!**).
   - **Test-Time Surprise-Gated Early-Exit**: `EE(0.0)` delivers **`1.3595` (BF16) / `1.4209` (BitNet) @ `73.7%` FLOPs** (67%–72% of Loop 2's gain at half the compute!).
3. **5-Domain Public Standard OOD (`L=2048`) & Real Lossless `MTP-4` Speculative Generation (`2.25×` GPU / `1.96×` CPU):**
   - `3.35 MB` table-free **`base_V6_ZeroStatic_BitNet`** breaks **sub-2.0 BPB on CPython Stdlib (`1.9908`**, beating `25.8 MB` BF16 `base_V6_Full_BF16` `2.0286`!), sets our **#1 overall Chinese neural BPB (`4.1481`)**, and slashes JSON OOD by `-0.345 BPB` (`2.5644 → 2.2197`).
   - Exact-integer factored `BitLinear` eval (`1.14e-07` parity) + `forward_verify_chunk()` + $O(1)$ episodic undo-log delivers **`100%` bit-identical (`5/5` GPU+CPU)** greedy generation on `base_V6_Full_BitNet` with **`2.18×–2.25×` GPU** (`81.5%–84.7%` acceptance, `3.46–3.56 B/step`) and **`1.96×` CPU Ryzen Zen 5** real wall-clock speedup on Wikipedia & Python!
4. **Native C++20 AVX-512 Tier-2 `3L` UTF-8 Chinese Rescue (`60/60` SHA-256 Bit-Exact Archives):**
   - Adding disjoint long-range Order-3 (`dt ∈ (2048, 65536]`, `1 UTF-8 Chinese char = 3 bytes`) to `epzip.exe` slashes 256 KB **`chinese_utf8_lit`** by **`-0.279` (12M) / `-0.284` (29M) / `-0.231 BPB` (`ZeroStatic` `3.765 → 3.535`, beating `gzip -9` `3.675`!)**, while also improving `PG-19` (`-0.045`, sub-2.0 at `1.986`), `JSON` (`-0.020`, `0.921`), and `Python` (`-0.010`, `1.626`).

![EP-BitNet v6 Hard Reasoning Benchmarks](results/v6_reasoner/figures/fig1_v6_hard_reasoning.png)
![EP-BitNet v6 enwik8 Ablations and Adaptive Depth](results/v6_reasoner/figures/fig2_v6_enwik8_ablation_and_depth.png)
![EP-BitNet v6 MTP-4 Speculative Decoding and Public OOD](results/v6_reasoner/figures/fig3_v6_mtp4_speculative_and_ood.png)
![EP-BitNet v6 Tier-2 3L Chinese AC Compression](results/v6_reasoner/figures/fig4_v6_tier2_3l_chinese_ac.png)

---

## 🌟 V5.1-Scaling Headline Breakthroughs (Full-Epoch `5.5M → 12M → 28.5M` + Dual-Scale 64 KB)

1. **Iso-Token Scaling Law (`5.5M → 12M → 28.5M`, 1.09 Epochs = 98.3M Bytes) & Shrinking 1.58-Bit Gap (`-41%`):**  
   - **V5.1 BF16 ($O(1)$ State)** scales `1.4310 → 1.3721 → 1.3308` on Full 5 MB `enwik8` Test (`L=1024`), breaking **`1.30 BPB` (`1.2992`)** at `L=2048` and beating matched **ICLR 2025 `Gated DeltaNet`** at all 3 scales (`1.5299 / 1.4312 / 1.3763`) plus **`RoPE Transformer`** (`1.4603 / 1.3820`).
   - **V5.1 1.58-Bit** scales `1.5156 (2.94 MB) → 1.4355 (4.41 MB) → 1.3807 (7.97 MB)` (`1.3487` @ `L=2048`). The quantization gap vs BF16 **shrinks monotonically by `-41%`** (`+0.0846 → +0.0634 → +0.0499 BPB`), and **`7.97 MB` 28.5M BitNet (`1.3807`) beats `21.90 MB` BF16 12M RoPE Transformer (`1.3820`)**!
2. **Exact `h_epi` Shannon Entropy Fix (`-0.0083 BPB`) & `2.98 MB ZeroStatic` Neural-Surprise OOD Gate (`S_neural - S_epi`):**  
   - Fixing unary-minus precedence in `OnlineEpisodicPrior` across PyTorch/Triton/C++ adds **`-0.0083 BPB`** (`1.4353 → 1.4270`) on controlled single-variable ablation (`small6`).
   - Table-free **`2.98 MB ZeroStatic`** ties `22.40 MB` BF16 `12M Gated DeltaNet` on `enwik8` (`1.4343` vs `1.4312`, `7.5×` smaller!), slashes authentic `SchemaStore JSON` OOD by **`-0.4282 BPB`** (`2.7089 → 2.2807`, zero in-domain tax!), and ranks **#1 across all 9 models on authentic Chinese literature (`4.1813`)**.
3. **Direction 2A Dual-Scale 64 KB Hippocampus vs `7-Zip PPMd` & `zstd -19` (80/80 SHA-256 Bit-Exact Archives):**  
   - On `1 KB` packets across all 5 authentic public domains: **5/5 clean sweep** vs `PPMd-8`, `PPMd-16`, `zstd -19`, and `zstd+dict`.
   - On `256 KB` long documents: Dual-Scale 64 KB slashes `SchemaStore JSON` by **`-0.626 BPB`** (`1.568 → 0.942`) and `CPython Stdlib` by **`-0.173 BPB`** (`1.837 → 1.664 / 1.636`, beating both `zstd -19 1.754` and `zstd+dict 1.675`), while `enwik8_test 256 KB` hits **`1.257 BPB`** (`42.3%` smaller than `PPMd-8 2.178`, `51.7%` smaller than `zstd -19 2.602`).
4. **Native C++20 `EPZ2` AVX-512 Cache-Residency Scaling (`1.71× → 5.31× → 10.14×` vs FP32):**  
   - At `28.5M` (`10.668 MB` `.epzmodel`, `6.625 MB` 2-bit weights L3-resident vs `114 MB` FP32 spilling to DRAM), native C++20 `AVX512_VNNI` hits **`10.14×` end-to-end single-core speedup** (`3,233 B/s`, `27,191 B/s` 16-stream, `348.5 GOPS`, `0.00e+00` int error).

![EP-BitNet v5.1 Iso-Token Scaling Law](results/v51_scaling/figures/fig1_v51_scaling_law.png)
![EP-BitNet v5.1 Multi-Scale Bit-Exact AC vs PPMd and zstd](results/v51_scaling/figures/fig3_v51_dualscale_multiscale_ac.png)

---

## 🚀 V5-Hippocampus Full-Stack Highlights (Algorithm × Edge CPU × Datacenter GPU)

1. **$O(1)$ Hippocampus Beats $O(N)$ Transformer on Full 5 MB `enwik8` & 412× Smaller State at 16K:**  
   Coupling a **1.58-bit slow neocortex (`BitLinear`)**, **Surprise-Gated Delta fast-weight hippocampus (`SurpriseGatedDeltaMixer`)**, **90 KB $O(1)$ `OnlineEpisodicPrior`**, and a **zero-parameter Causal Surprise-Gap OOD Gate** achieves **`1.5225 Test BPB`** at 12M (`1.4891` continuous `L=2048`), beating `V5_Transformer_Episodic` (`1.5389`) while holding runtime state constant at **`0.699 MB`** up to `L=16,384` (vs. `288.11 MB` KV-cache, **412× smaller**). Our **`4.41 MB` 1.58-bit flagship** (`1.5731`) and **`2.98 MB` zero-offline-table BitNet** (`1.5711`) both beat `21.90 MB` full-precision RoPE Transformer (`1.5924`).
2. **Real-Text Wikipedia Needle-in-a-Haystack & 8× Extrapolation (`1.2% → 100.0%`):**  
   On cross-delimiter associative recall + 50% dynamic key overwrite buried inside real `enwik8` distractors (`L_train=256 → L=2048`), V4 additive GLA fails (`1.2%–1.9%`) and fair `ConvTransformer` collapses (`100.0% → 30.2%`), while **`0.69 MB` 1.58-bit `V5_Hippocampus_BitNet`** holds **`99.9% → 99.0%`** (`V5_DeltaSSM`: `100.0%`).
3. **3-Seed Statistical Significance (`> 5σ`) & 5-Domain Zero-Shot Lossless Compression > `zstd -19`:**  
   Across 3 seeds at `small6` (`1,600` steps), dual-surprise gating delivers `-0.0163 BPB` (`1.6098 ± 0.0014 → 1.5935 ± 0.0033`, `5.9×` lower variance than Transformer `1.6398 ± 0.0194`). Across **25 uniformly-spaced 1 KB packets over 5 domains** (100% bit-exact), our English-only `4.41 MB` 1.58-bit model zero-shot beats cold `zstd -19` on **all 5 domains** (`enwik8 1.508`, `Python 2.619`, `JSON 2.945`, `Chinese UTF-8 4.691`, `LaTeX 3.391`).
4. **Edge CPU Engine — Zero-Dependency Native C++20 2-Bit `epzip` (`5.813 MB`, 100% L3-Resident):**  
   Real 2-bit packed binary with 5 exact-parity GEMV backends (`0.00e+00` error: `SCALAR`, `FP32_SIMD`, `AVX2_VPSIGNB`, `AVX2_TMAC_LUT`, `AVX512_VNNI`), proving a 3-tier L3-cache speedup law vs. C++ AVX-512 FP32 FMA: **`3.55×` microbench (`173 GOPS`) → `5.09×–5.22×` single-core E2E (`5.8 KB/s`, `50×–105×` vs. PyTorch) → `9.35×` 16-stream parallel (`43.9 KB/s`, `396×–794×` vs. PyTorch)**, compressing 64 KB `enwik8` to **`1.509 BPB`** (`47.7%` smaller than `zstd -19`, SHA-256 bit-exact), plus native CPU `generate` & persistent-hippocampus `repl`.
5. **GPU Engine — Blackwell `sm_120` `Triton G2` (`gpu_triton/`, integrated via `--use-triton`):**  
   - **SRAM-Resident Chunkwise Gated Delta (Fwd + Analytical Bwd)**: **`6.12× (L=512) → 18.53× (L=4096)`** speedup & **`-67.6%`** activation VRAM (`min_cos = 0.9999999`);
   - **Real 2-Bit Packed `W2A8` INT8 Tensor Cores (`0.00` Int Err, `8.00×` smaller HBM)**: beats BF16 cuBLAS **`1.84× ~ 6.19×`** on `50M–7B` shapes;
   - **End-to-End Training (`fwd+bwd+AdamW`)**: **`2.34×–3.52×`** faster (`75–79k tok/s` at `L=512..2048`), **`-32% ~ -38%`** peak VRAM (`28.5M` fits in `2.61 GB`!);
   - **CUDA-Graphed Streaming & Batched Serving**: **`1,591 B/s`** @ `B=1` (`32.8×` vs Eager, `1.65×` vs CG-BF16) and **`105,589 B/s` (`105.6 KB/s`)** @ `B=128` (`2.00×` vs CG-BF16 cuBLAS).

![EP-BitNet v5 Native C++20 CPU Acceleration Benchmark](results/v5_cpu_epzip/fig_epzip_cpu_benchmark.png)
![EP-BitNet v5 GPU Triton G2 Acceptance Benchmark](results/v5_gpu_triton/fig_gpu_triton_benchmark.png)

---

## 📦 Historical V4 Baseline Reference (`main` Branch)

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
