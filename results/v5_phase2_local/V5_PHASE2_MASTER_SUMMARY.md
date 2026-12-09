# EP-BitNet v5-Hippocampus Phase 2 Master Results (Colab L4/A100)

## Part 1: Fair Byte-MQAR + 50% Overwrite + 2x/4x/8x Extrapolation (`L_train=256`, `K=24`)
| Model | Packed MB | `L=256` | `Overwrite 50%` | `2x (L=512)` | `4x (L=1024)` | `8x (L=2048)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | 3.85 | **6.9%** | **5.2%** | **6.1%** | **5.6%** | **5.2%** |
| `V5_B0_ConvTransformer` | 3.85 | **100.0%** | **99.9%** | **88.5%** | **48.3%** | **32.3%** |
| `V4_B1_LinearSSM` | 3.87 | **1.2%** | **1.5%** | **1.5%** | **1.2%** | **1.6%** |
| `V5_DeltaSSM_Pure` | 3.87 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `V5_Hippocampus_BF16` | 3.98 | **100.0%** | **99.6%** | **100.0%** | **99.6%** | **99.2%** |
| `V5_Hippocampus_BitNet` | 0.69 | **99.8%** | **99.0%** | **99.7%** | **99.7%** | **98.7%** |

## Part 2: small6 (5.5M, 1600 steps) 2x2 Orthogonal Ablation
### Full 5 MB `enwik8` Test & Zero-Shot OOD BPB (`L=2048` continuous; `L=512` fair for Transformer)
| Model | Total Size | Val (5MB) | **Test (5MB)** | Python (OOD) | JSON (OOD) | Chinese (OOD) | LaTeX (OOD) | `tau` (en→json) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `V4_Flat_BF16` | 11.86 MB | 1.7234 | **1.7126** | **4.0752** | **5.5004** | **5.5571** | **4.0063** | `0.00->0.00` |
| `V5_GLA_Episodic_BF16` | 11.88 MB | 1.6194 | **1.5941** | **2.6977** | **3.0361** | **4.3183** | **3.2649** | `0.03->0.87` |
| `V5_Delta_Flat_BF16` | 11.86 MB | 1.7303 | **1.7186** | **4.0297** | **5.6283** | **5.5355** | **4.1431** | `0.00->0.00` |
| `V5_Hippocampus_OOD_BF16` | 11.88 MB | 1.6211 | **1.5974** | **2.7243** | **3.0627** | **4.4818** | **3.3068** | `0.03->0.87` |
| `V5_Hippocampus_OOD_BitNet` | 2.94 MB | 1.6922 | **1.6589** | **2.7537** | **3.0816** | **4.4990** | **3.3559** | `0.03->0.87` |
| `V5_Transformer_Episodic_BF16` | 11.37 MB | 1.6595 | **1.6300** | **3.4272** | **4.1166** | **4.9386** | **3.6163** | `0.01->0.73` |
| `V5_Abl_NoSurpriseGate_BF16` | 11.67 MB | 1.6350 | **1.6112** | **2.7117** | **3.0688** | **4.5185** | **3.3581** | `0.03->0.87` |

## Part 3: base (12M, 2000 steps) Flagship Suite
### Full 5 MB `enwik8` Test & Zero-Shot OOD BPB (`L=2048` continuous; `L=512` fair for Transformer)
| Model | Total Size | Val (5MB) | **Test (5MB)** | Python (OOD) | JSON (OOD) | Chinese (OOD) | LaTeX (OOD) | `tau` (en→json) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `V5_Hippocampus_OOD_BF16` | 24.16 MB | 1.5425 | **1.5225** | **2.6424** | **2.9456** | **4.4493** | **3.2038** | `0.03->0.87` |
| `V5_Hippocampus_OOD_BitNet` | 4.41 MB | 1.5989 | **1.5731** | **2.7136** | **3.0249** | **4.4308** | **3.2742** | `0.03->0.87` |
| `V5_Transformer_Episodic_BF16` | 23.66 MB | 1.5669 | **1.5389** | **3.2880** | **3.8436** | **4.7200** | **3.4620** | `0.01->0.73` |
| `V5_Delta_Flat_BF16` | 24.13 MB | 1.6322 | **1.6260** | **3.9477** | **5.0201** | **5.4922** | **3.9121** | `0.00->0.00` |

### Bit-Exact 32-Bit Streaming Arithmetic Compression (2 KB Contiguous Slice, 100% Lossless Verified)
| Domain | `gzip -9` | `bzip2 -9` | `zstd -19` | `Static 1.4MB` | `Episodic 90KB` | `V5_Hippocampus_OOD_BF16` | `V5_Hippocampus_OOD_BitNet` | `V5_Transformer_Episodic_BF16` | `V5_Delta_Flat_BF16` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `enwik8_in` | 4.371 | 4.848 | 4.387 | 2.203 | 4.606 | **1.191** | **1.254** | **1.258** | **1.250** |
| `python_code` | 3.582 | 3.894 | 3.609 | 4.867 | 3.797 | **3.023** | **3.109** | **3.250** | **3.918** |
| `json_logs` | 2.981 | 3.203 | 3.027 | 6.547 | 3.090 | **3.144** | **3.195** | **3.824** | **4.957** |
| `chinese_utf8` | 5.359 | 5.613 | 5.410 | 6.906 | 5.519 | **4.922** | **4.879** | **5.113** | **5.789** |
| `latex_paper` | 4.438 | 4.883 | 4.496 | 4.394 | 4.844 | **2.992** | **3.027** | **3.141** | **3.430** |

## Part 4: Long-Context O(1) Streaming State Memory Audit (`base` 12M)
| Model | `L=512` State | `L=2048` State | `L=8192` State | `L=16384` State |
| :--- | ---: | ---: | ---: | ---: |
| `V5_Transformer_Episodic_BF16` | 9.111 MB | 36.111 MB | 144.111 MB | 288.111 MB |
| `V5_Hippocampus_OOD_BF16` | 0.699 MB | 0.699 MB | 0.699 MB | 0.699 MB |
| `V5_Hippocampus_OOD_BitNet` | 0.699 MB | 0.699 MB | 0.699 MB | 0.699 MB |

