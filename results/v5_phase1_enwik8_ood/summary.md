# V5-Hippocampus Bench 2: Full 90 MB `enwik8` + Zero-Shot OOD Adaptation

All models trained ONLY on English Wikipedia (`enwik8`, 800 steps, `small6` ~5.2M, `bs=32`, `L=512`, 1.41 MB OOF static prior).

## 1. Full 5 MB `enwik8` Test & Deployed Size
| Model | Total Deployed | Val BPB (5 MB) ↓ | Test BPB (5 MB) ↓ | Peak VRAM | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `V4_Flat_BF16` | 11.86 MB | 1.8595 | **1.8401** | 3702 MB | 331.0s |
| `V5_Delta_Flat_BF16` | 11.86 MB | 1.8573 | **1.8407** | 4504 MB | 435.5s |
| `V5_Hippocampus_BF16` | 11.88 MB | 1.7249 | **1.6903** | 4568 MB | 628.5s |
| `V5_Hippocampus_BitNet` | 2.94 MB | 1.7768 | **1.7407** | 5289 MB | 705.1s |
| `V5_Abl_NaiveEpisodic` | 11.88 MB | 1.7616 | **1.7148** | 4568 MB | 234.4s |

## 2. Zero-Shot OOD Streaming BPB (`L=2048` continuous; NO fine-tuning!) & Automatic Gate Shift
| Model / Prior | `enwik8` (In) ↓ | Python Code (OOD) ↓ | JSON Logs (OOD) ↓ | Chinese UTF-8 (OOD) ↓ | Gates (`lam_stat / lam_epi`) on enwik8 → Chinese |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Static_Prior_1.41MB` | 2.3837 | 5.2448 | 7.0469 | 6.9482 | — |
| `Online_Episodic_90KB` | 4.2387 | 3.1039 | 3.0303 | 5.0357 | — |
| `V4_Flat_BF16` | 1.8707 | **4.3259** | **5.3989** | **5.5994** | `0.11/0.00` → `0.13/0.00` |
| `V5_Delta_Flat_BF16` | 1.8666 | **4.3133** | **5.5409** | **5.6847** | `0.11/0.00` → `0.13/0.00` |
| `V5_Hippocampus_BF16` | 1.6583 | **2.9137** | **3.6733** | **4.5828** | `0.09/0.14` → `0.11/0.32` |
| `V5_Hippocampus_BitNet` | 1.7137 | **2.9638** | **3.8362** | **4.5455** | `0.11/0.14` → `0.10/0.32` |
| `V5_Abl_NaiveEpisodic` | 1.6787 | **2.6902** | **3.2367** | **4.2524** | `0.80/0.19` → `0.25/0.43` |
| `V4_B0_Plus_AntiShadow_ref1600` | 1.6796 | **3.7431** | **4.8536** | **5.3563** | `0.09/0.00` → `0.11/0.00` |

## 3. Bit-Exact 32-Bit Streaming Arithmetic Compression (2 KB Contiguous Slice per Domain, 100% Lossless Verified)
| Domain (2 KB) | `gzip -9` | `bzip2 -9` | `zstd -19` | `Static 1.4MB` | `Episodic 90KB` | `V4_Flat_BF16` | `V5_Hippocampus_BF16` | `V5_Hippocampus_BitNet` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `enwik8_in_domain` | 4.371 | 4.848 | 4.387 | 2.203 | 4.606 | 1.543 | **1.410** | **1.457** |
| `python_code` | 3.582 | 3.894 | 3.609 | 4.867 | 3.797 | 4.219 | **3.172** | **3.176** |
| `json_logs` | 2.981 | 3.203 | 3.027 | 6.547 | 3.090 | 5.469 | **3.891** | **3.988** |
| `chinese_utf8` | 5.359 | 5.613 | 5.410 | 6.906 | 5.519 | 5.922 | **5.090** | **5.008** |
