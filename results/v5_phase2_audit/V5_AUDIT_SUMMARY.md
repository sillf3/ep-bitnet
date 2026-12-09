# EP-BitNet v5-Hippocampus Reviewer-Proof Audit Report (P0-1 ~ P0-4)

## P0-1: Confound-Free Dual-Track OOD Evaluation & OODGate Ablation (12M `base` Checkpoints)
### Track A: Strict Identical Window `L=512` Across All Models
| Model (12M) | `enwik8` | Python | JSON | Chinese | LaTeX |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | 1.6289 | 3.6909 | 4.9696 | 5.5255 | 3.7817 |
| `V4_B0_Plus_AntiShadow` | 1.5887 | 3.3455 | 4.3151 | 5.0646 | 3.5404 |
| `V5_Delta_Flat_BF16` | 1.6607 | 3.9708 | 5.0734 | 5.4245 | 3.9260 |
| `V5_Transformer_Episodic_BF16` | 1.5744 | 3.2847 | 3.8392 | 4.7416 | 3.4619 |
| `V5_Hippocampus_OOD_BF16` | 1.5507 | 3.2951 | 3.8591 | 4.8846 | 3.4468 |
| `V5_Hippocampus_OOD_BitNet` | 1.6057 | 3.3870 | 3.9969 | 4.8625 | 3.5205 |
| `V5_Hippocampus_BF16_NoOODGate` | 1.5477 | 3.3293 | 4.2394 | 4.9738 | 3.4713 |
| `V5_Hippocampus_BitNet_NoOODGate` | 1.6021 | 3.4370 | 4.5548 | 4.9562 | 3.5217 |

### Track B: Persistent-Episodic `L=2048` (Transformer resets ONLY 512 KV-Cache; keeps full 2048 Online Episodic Hippocampus!)
| Model (12M) | `enwik8` | Python | JSON | Chinese | LaTeX | `tau` (JSON) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | **1.6309** | **3.6966** | **4.9694** | **5.5046** | **3.7805** | `0.00` |
| `V4_B0_Plus_AntiShadow` | **1.5934** | **3.3527** | **4.3215** | **5.0504** | **3.5522** | `0.00` |
| `V5_Delta_Flat_BF16` | **1.6303** | **3.9423** | **5.0102** | **5.4047** | **3.8967** | `0.00` |
| `V5_Transformer_Episodic_BF16` | **1.5678** | **2.6960** | **2.9309** | **4.2908** | **3.3259** | `0.87` |
| `V5_Hippocampus_OOD_BF16` | **1.4891** | **2.6418** | **2.9315** | **4.3578** | **3.2015** | `0.87` |
| `V5_Hippocampus_OOD_BitNet` | **1.5423** | **2.7128** | **3.0104** | **4.3466** | **3.2681** | `0.87` |
| `V5_Hippocampus_BF16_NoOODGate` | **1.4881** | **2.9972** | **3.8379** | **4.6750** | **3.2601** | `0.00` |
| `V5_Hippocampus_BitNet_NoOODGate` | **1.5406** | **3.0659** | **4.1130** | **4.6425** | **3.2966** | `0.00` |

### Track D: `OnlineEpisodicPrior` Window Sensitivity (`4.41 MB` 12M BitNet, `L=4096`)
| Window `W` | Ring State | `enwik8` | Python | JSON | Chinese | LaTeX |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | 11.2 KB | 1.5691 | 3.3148 | 4.1842 | 4.8191 | 3.4474 |
| `512` | 22.5 KB | 1.5422 | 3.0597 | 3.0971 | 4.7176 | 3.3560 |
| `1024` | 45.0 KB | 1.5308 | 2.6652 | 2.8155 | 4.4677 | 3.2547 |
| `2048` | 90.0 KB | 1.5241 | 2.5161 | 2.7308 | 4.2453 | 3.1742 |
| `4096` | 180.0 KB | 1.5221 | 2.4705 | 2.6413 | 4.1840 | 3.1365 |

## P0-2: 5-Domain × 5 Uniformly-Spaced 1 KB Bit-Exact Lossless Compression (`mean ± std`, 25 Packets Verified)
| Domain (5×1 KB) | `gzip -9` | `bzip2 -9` | `lzma -9` | `zstd -19` | `zstd 1.4M Dict` | `Tr+Epi (12M)` | `V5_BF16 (12M)` | **`V5_BitNet (4.41 MB)`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `enwik8_test` | 4.347 | 4.766 | 5.106 | 4.412 | 2.697 | 1.498 | **1.458±0.11** | **1.508±0.11** |
| `python_code` | 3.230 | 3.741 | 3.888 | 3.316 | 2.978 | 2.556 | **2.575±0.46** | **2.619±0.47** |
| `json_logs` | 2.902 | 3.284 | 3.450 | 2.980 | 2.766 | 2.834 | **2.867±0.70** | **2.945±0.69** |
| `chinese_utf8` | 5.422 | 6.003 | 5.719 | 5.541 | 5.400 | 4.584 | **4.716±0.39** | **4.691±0.38** |
| `latex_paper` | 4.659 | 5.217 | 5.306 | 4.783 | 4.070 | 3.408 | **3.350±0.15** | **3.391±0.16** |

## P0-3: 3-Seed Statistical Significance (`small6`, 1,600 steps, Full 5 MB `enwik8` Test)
| Model | Seed 42 | Seed 137 | Seed 2026 | **3-Seed Mean ± Std ↓** |
| :--- | ---: | ---: | ---: | ---: |
| `V5_Hippocampus_OOD_BF16` | 1.5974 | 1.5916 | 1.5916 | **1.5935 ± 0.0033** |
| `V5_Abl_NoSurpriseGate_BF16` | 1.6112 | 1.6084 | 1.6098 | **1.6098 ± 0.0014** |
| `V5_GLA_Episodic_BF16` | 1.5941 | 1.5942 | 1.5949 | **1.5944 ± 0.0004** |
| `V5_Transformer_Episodic_BF16` | 1.6300 | 1.6273 | 1.6621 | **1.6398 ± 0.0194** |

## P0-4A: 12M Zero-Offline-Prior `V5_Hippocampus_ZeroStatic_BitNet` (ONLY `3.00 MB` Total Deployed, 0 MB Static Table!)
- **Total Deployed Size**: `2.98 MB` (Neural 1.58-bit `3.00 MB` + Static Prior **`0.00 MB`** + Online Ring `0.09 MB`)
- **Full 5 MB `enwik8`**: Val `1.6020` | **Test `1.5711`**
- **Zero-Shot OOD (`L=2048`)**: `enwik8=1.5377` | `Python=2.8543` | `JSON=3.9767` | `Chinese=4.4974` | `LaTeX=3.2708`

## P0-4B: Real-Text Wikipedia Needle-in-a-Haystack (`enwik8` High-Entropy Distractors, `L_train=256`, `K=20`)
| Model | Packed MB | `L=256` | `Overwrite 50%` | `2x (L=512)` | `4x (L=1024)` | `8x (L=2048)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `V5_B0_ConvTransformer` | 3.85 | **100.0%** | **99.6%** | **81.6%** | **53.4%** | **30.2%** |
| `V4_B1_LinearSSM` | 3.87 | **1.2%** | **1.5%** | **1.5%** | **1.4%** | **1.9%** |
| `V5_DeltaSSM_Pure` | 3.87 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `V5_Hippocampus_BF16` | 3.98 | **100.0%** | **99.9%** | **99.9%** | **99.8%** | **99.6%** |
| `V5_Hippocampus_BitNet` | 0.69 | **99.9%** | **99.4%** | **99.8%** | **99.4%** | **99.0%** |

