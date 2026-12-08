# EP-BitNet v5-Hippocampus Phase 1 轻量验证报告

> **分支**：`v5-hippocampus`（独立于 `main`，`main` 保持 V4 封箱版不变）  
> **硬件**：NVIDIA GeForce RTX 5070 Laptop GPU（8 GB VRAM，原生 BF16）  
> **核心路线**：互补学习系统（Complementary Learning Systems, CLS）= **1.58-bit 慢速新皮层 (`BitLinear`) + 惊奇度门控神经快权重海马 (`SurpriseGatedDeltaMixer`) + $O(1)$ 非参在线情景海马 (`OnlineEpisodicPrior`, ~90 KB) + 双重反遮蔽训练律**

---

## 一、底层数学与工程验证（`tests/test_v5.py` + `tests/test_v4.py`）

* **严格因果性**：全部 7 组 V5 模型 `future_grad == 0.0e+00`，100% 有限参数梯度覆盖。
* **真 $O(1)$ 流式一致**：
  * `OnlineEpisodicPrior`（含环缓冲区覆盖回绕 `W=32` / `W=128`）：归一化误差 `3.0e-7`，`forward() == step()` 误差 `< 1e-6`，1-shot 中文 UTF-8 复现惊奇度从 `7.98 bits → 0.01 bits`；
  * `SurpriseGatedDeltaMixer`（Chunkwise WY 变换 vs 单步 `step()`，`L=85, C=32`）：误差 `1.45e-6`，精确键值覆写误差 `1.8e-7`、正交键保持误差 `1.8e-7`；
  * 全部 7 组 V5 端到端模型 `forward_step == forward` 误差 `1.43e-6 ~ 3.81e-6`，确定性误差 **`0.0`**（修复了 CUDA `scatter_add_` 浮点原子加非确定性），32-bit 算术编码 100% 逐比特无损闭环；
  * V4 全部 15 组回归测试零回退。

---

## 二、Bench 1：跨分隔符字节级 MQAR + 动态键值覆写 + 4× 长度外推

严格在 `L=256`（`K=24` 对，`<k>=<v>` 写入 → `<k>:<v>` 查询防 N-gram 偷抄，训练期 25% 覆写）上训练 800 步；零微调评测 50% 动态覆写与 2× / 4× 长度外推：

| Model | Packed Size | Train Time | In-Len `L=256` | Overwrite `50%` | 2× Extrap `L=512` | 4× Extrap `L=1024` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | 3.85 MB | 40.9s | 6.6% | 4.6% | 6.0% | 4.8% |
| `V4_B1_LinearSSM`（V4 加法型） | 3.87 MB | 87.0s | 1.5% | 1.7% | 1.6% | 1.9% |
| **`V5_DeltaSSM_Pure`** | 3.87 MB | 179.2s | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **`V5_Hippocampus_BF16`** | 3.98 MB | 222.6s | **100.0%** | **99.7%** | **99.9%** | **99.7%** |
| **`V5_Hippocampus_BitNet`（1.58-bit）** | **0.69 MB** | 301.1s | **99.8%** | **98.8%** | **99.5%** | **98.7%** |

* **结论**：在完全相同的 `short_conv (k=4)` 与 $O(1)$ 状态内存下，V4 加法型 `LinearSSM` 停在随机猜（`1.5%`），而 V5 门控 Delta 快权重海马一举拉满到 **`100.0%`**，连仅 **`0.69 MB`** 的 1.58-bit 慢皮层 + 海马快权重都能在 **4× 超长外推和 50% 动态键值覆写**上稳居 **`98.7%–99.8%`**。

---

## 三、Bench 2：完整 90 MB `enwik8` 同域 + 零样本 OOD 跨域流式压缩

全部模型**仅在英文维基 `enwik8` 上训练 800 步**（`small6` ~5.5M，`bs=32, L=512`，1.41 MB OOF 静态先验），零微调直接评测全量 5 MB `enwik8` Test 与三大零样本 OOD 域（Python 源码、JSON 日志、中文 UTF-8 技术文档）：

### 1. 全量 5 MB `enwik8` 同域实测
| Model | Total Deployed | Val BPB (5 MB) ↓ | Test BPB (5 MB) ↓ | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: |
| `V4_Flat_BF16` | 11.86 MB | 1.8595 | 1.8401 | 3702 MB |
| `V5_Delta_Flat_BF16` | 11.86 MB | 1.8573 | 1.8407 | 4504 MB |
| **`V5_Hippocampus_BF16`** | **11.88 MB** | **1.7249** | **1.6903 (`-0.1498`)** | 4568 MB |
| **`V5_Hippocampus_BitNet` (1.58-bit)** | **2.94 MB** | **1.7768** | **1.7407 (`-0.0994`)** | 5289 MB |
| `V5_Abl_NaiveEpisodic`（无反遮蔽） | 11.88 MB | 1.7616 | 1.7148 (`+0.0245` 退化) | 4568 MB |

### 2. 零样本 OOD 流式 BPB（`L=2048` 连续流，零微调）与自动门控迁移
| Model / Prior | `enwik8` ↓ | Python Code ↓ | JSON Logs ↓ | Chinese UTF-8 ↓ | `lam_stat / lam_epi` (`enwik8 → Chinese`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Static_Prior_1.41MB` | 2.3837 | 5.2448 | 7.0469 | 6.9482 | — |
| `Online_Episodic_90KB` | 4.2387 | 3.1039 | 3.0303 | 5.0357 | — |
| `V4_Flat_BF16` | 1.8707 | 4.3259 | 5.3989 | 5.5994 | `0.11/0.00` → `0.13/0.00` |
| `V4_B0_Plus_AntiShadow` (1600步) | 1.6796 | 3.7431 | 4.8536 | 5.3563 | `0.09/0.00` → `0.11/0.00` |
| **`V5_Hippocampus_BF16`** | **1.6583** | **2.9137** | **3.6733** | **4.5828** | `0.09/0.14` → **`0.11/0.32`** |
| **`V5_Hippocampus_BitNet` (2.94 MB)** | **1.7137** | **2.9638** | **3.8362** | **4.5455** | `0.11/0.14` → **`0.10/0.32`** |
| `V5_Abl_NaiveEpisodic`（参考） | 1.6787 | 2.6902 | 3.2367 | 4.2524 | `0.80/0.19` → `0.25/0.43` |

### 3. 2 KB 连续流 32-bit 逐比特无损算术压缩（100% Bit-Exact Verified）
| Domain (2 KB) | `gzip -9` | `bzip2 -9` | `zstd -19` | `V4_Flat_BF16` | **`V5_Hippocampus_BF16`** | **`V5_Hippocampus_BitNet` (2.94 MB)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `enwik8` (同域) | 4.371 | 4.848 | 4.387 | 1.543 | **1.410** | **1.457** |
| **`python_code` (零样本)** | 3.582 | 3.894 | 3.609 | 4.219 | **3.172** | **3.176** |
| `json_logs` (零样本) | 2.981 | 3.203 | 3.027 | 5.469 | **3.891** | **3.988** |
| **`chinese_utf8` (零样本)** | 5.359 | 5.613 | 5.410 | 5.922 | **5.090** | **5.008** |

---

## 四、关键科学发现与寒假 V5 正式版升级靶点

1. **方向彻底跑通**：V5-Hippocampus 同时打穿了 V4 的两大命门——① 联想回忆与动态覆写从 `1.5% → 99.8%–100.0%`（4× 长度外推几乎零衰减）；② 同域 `enwik8` 暴降 **`-0.1498 BPB`**，且 **`2.94 MB` 1.58-bit 英文模型零样本压缩 Python 代码与中文 UTF-8 双双正面打爆 `gzip -9` / `bzip2 -9` / `zstd -19`**！
2. **重要新发现（OOD 门控校准缺口）**：`V5_Abl_NaiveEpisodic` 虽然在同域被静态遮蔽拖垮（`1.7148` vs `1.6903`），但在极端 OOD（Python / JSON / 中文）上却因 `lam_epi` 涨到 `0.43` 而拿到更低 BPB（`2.69 / 3.24 / 4.25`）。这说明 `V5_Hippocampus` 的 `episodic_gate_init_bias=-2.0 + dropout=0.5` 在极端 OOD 下**略微压抑了在线海马权重上限**（只升到 `0.32`，在纯 JSON 上因此落后于 `zstd -19` 的 `3.027`）。
3. **寒假 V5 正式版（Phase 2）直接攻坚点**：
   * 设计 **OOD 自适应非对称门控 / Log-Linear 概率混合（Asymmetric OOD Gate Calibration）**，兼得同域 `< 1.65 BPB` 与极端 OOD（JSON / Python / 中文）全面反杀 `zstd -19`；
   * 扩展至 `base`（12M）及实验室多卡 `30M–120M` 规模，并引入多查询大海捞针（`4K–64K` 真实文本 NIAH）与 3 种子显著性验证。
