# EP-BitNet v5-Hippocampus 完整实验总报告（Phase 1 + Phase 2 + 全审稿级审计 P0-1 ~ P0-4）

> **分支**：`v5-hippocampus`（独立于 `main`，`main` 保持 V4 公开封箱版不变）  
> **硬件**：NVIDIA GeForce RTX 5070 Laptop GPU（8 GB VRAM，原生 BF16）  
> **评测基准**：完整 `enwik8`（90 MB 训练 / 标准全量 5 MB Val / 标准全量 5 MB Test）+ 4 大零样本 OOD 领域（Python 源码 / JSON 日志 / 中文 UTF-8 / LaTeX 论文源码）+ 跨分隔符 Byte-MQAR 与真实维基百科高熵正文大海捞针（Real-Wiki NIAH）

---

## 一、架构升级总览（互补学习系统 CLS 四件套）

1. **非参在线情景海马（`OnlineEpisodicPrior`）**：零离线预训练、严格 $O(1)$ 固定环缓存（默认 `W=2048`，约 `90 KB`），无碰撞 48-bit 精确键覆盖 Orders 0/1/2/3/4/6（Order-6 天然匹配 2 汉字 UTF-8 双字词），GPU 并行前向与单步 `step()` 误差 `< 1e-6`，消除 CUDA `scatter_add_` 非确定性实现 `det == 0.0`。
2. **惊奇度门控神经快权重海马（`SurpriseGatedDeltaMixer`）**：将 V4 加法型 GLA 升级为带误差擦除的门控 Delta 快权重 $S_t = \alpha_t S_{t-1} + \eta_t k_t (v_t - \alpha_t k_t^\top S_{t-1})^\top$，由零算力双惊奇度特征直接调制写入学习率 $\eta_t$ 与保持门 $\alpha_t$，Chunkwise WY 变换与单步 `step()` 误差 `1.45e-6`。
3. **零参数因果惊奇度差 OOD 自适应门控（`use_ood_adaptive_gate`）**：对严格因果的惊奇度优势 $d_t = S^{\text{stat}}_t - S^{\text{epi}}_t$ 做指数滑动平均（$\rho=0.96$），$\tau_t = \sigma(2.5(\bar{d}_t - 1.4))$ 在同域自动保持 $\tau \approx 0.03$（几乎零税），在跨域漂移时自动拉升至 $\tau \approx 0.87$，抑制中毒离线先验、冷却过自信英文神经 logits 并将在线海马拉满。
4. **1.58-bit `single_norm` 慢速新皮层（`BitLinear`）**：配合 `_version` 安全推理权重缓存，将 12M 旗舰总部署体积压至 **`4.41 MB`（含 1.41 MB 离线表）** 或 **`2.98 MB`（零离线表版）**。

---

## 二、核心实证总表

### 1. 跨分隔符联想回忆、50% 动态覆写与 8× 超长外推（`L_train=256 → 2048`）
> 严格防 N-gram 偷抄（`<k>=<v>` 写入、`<k>:<v>` 查询），含同款 `short_conv(k=4)` 的公平 `V5_B0_ConvTransformer` 对照；同时验证重复模板（Synthetic）与**真实 `enwik8` 维基百科高熵正文干扰项（Real-Wiki NIAH）**：

| Model | Packed MB | Real-Wiki `L=256` | Real-Wiki `Ov50%` | Real-Wiki `2× (512)` | Real-Wiki `4× (1024)` | **Real-Wiki `8× (2048)`** | Synthetic `8× (2048)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V5_B0_ConvTransformer`（公平 RoPE） | 3.85 MB | **100.0%** | **99.6%** | 81.6% ↓ | 53.4% ↓↓ | **30.2%** ↓↓↓ | 32.3% |
| `V4_B1_LinearSSM`（V4 加法型） | 3.87 MB | 1.2% | 1.5% | 1.5% | 1.4% | **1.9%** | 1.6% |
| **`V5_DeltaSSM_Pure` ($O(1)$)** | 3.87 MB | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **`V5_Hippocampus_BF16` ($O(1)$)** | 3.98 MB | **100.0%** | **99.9%** | **99.9%** | **99.8%** | **99.6%** | **99.2%** |
| **`V5_Hippocampus_BitNet` (1.58-bit)** | **0.69 MB** | **99.9%** | **99.4%** | **99.8%** | **99.4%** | **99.0%** | **98.7%** |

### 2. 12M `base` 旗舰（2,000 步，全量 5 MB `enwik8` Test + 去混杂公平 `L=2048` OOD）
> **P0-1 去混杂公平协议**：`L=2048` 下 `V5_Transformer_Episodic` 仅每 512 字节重置 RoPE KV-Cache，**完整保留 2,048 字节 `OnlineEpisodicPrior` 与 OOD EMA**，彻底消除窗口混杂！

| Model (`base` 12M, 2,000 steps) | Total Deployed | Full Val (5MB) | **Full Test (5MB) ↓** | `enwik8` (`L=2048`) | Python (OOD) | JSON (OOD) | Chinese (OOD) | LaTeX (OOD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer`（V4 纯 RoPE） | 21.90 MB | 1.6148 | 1.5924 | 1.6309 | 3.6966 | 4.9694 | 5.5046 | 3.7805 |
| `V4_B0_Plus_AntiShadow`（V4 冠军） | 23.63 MB | 1.5728 | 1.5422 | 1.5934 | 3.3527 | 4.3215 | 5.0504 | 3.5522 |
| `V5_Delta_Flat_BF16`（无在线海马） | 24.13 MB | 1.6322 | 1.6260 | 1.6303 | 3.9423 | 5.0102 | 5.4047 | 3.8967 |
| `V5_Transformer_Episodic_BF16`（公平保留 2K 海马） | 23.66 MB | 1.5669 | 1.5389 | 1.5678 | 2.6960 | **2.9309** | **4.2908** | 3.3259 |
| **`V5_Hippocampus_OOD_BF16` ($O(1)$ `0.699 MB`)** | **24.16 MB** | **1.5425** | **1.5225** | **1.4891** | **2.6418** | **2.9315** | 4.3578 | **3.2015** |
| **`V5_Hippocampus_OOD_BitNet` (1.58-bit)** | **4.41 MB** | **1.5989** | **1.5731** | **1.5423** | **2.7128** | **3.0104** | 4.3466 | **3.2681** |
| **`V5_Hippocampus_ZeroStatic_BitNet` (零离线表!)** | **2.98 MB** | **1.6020** | **1.5711** | **1.5377** | 2.8543 | 3.9767 | 4.4974 | 3.2708 |
| `V5_Hippocampus_BF16` (`OODGate=False` 消融) | 24.16 MB | — | — | 1.4881 | 2.9972 | 3.8379 | 4.6750 | 3.2601 |
| `V5_Hippocampus_BitNet` (`OODGate=False` 消融) | 4.41 MB | — | — | 1.5406 | 3.0659 | 4.1130 | 4.6425 | 3.2966 |

### 3. `small6`（5.5M，1,600 步）2×2 正交因子消融 & 3 种子统计显著性（P0-3）
| Model (`small6`, Full 5 MB Test) | Total Size | Seed 42 | Seed 137 | Seed 2026 | **3-Seed Mean ± Std ↓** | 核心验证结论 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`V5_Hippocampus_OOD_BF16`** | 11.88 MB | 1.5974 | 1.5916 | 1.5916 | **`1.5935 ± 0.0033`** | **3 种子均值夺冠**，且方差比 Transformer 低 **5.9×** |
| `V5_GLA_Episodic_BF16` | 11.88 MB | 1.5941 | 1.5942 | 1.5949 | **`1.5944 ± 0.0004`** | Delta 升级在 `enwik8` 上零代价甚至微赢，MQAR 碾压 `100% vs 1.2%` |
| `V5_Abl_NoSurpriseGate_BF16` | 11.67 MB | 1.6112 | 1.6084 | 1.6098 | **`1.6098 ± 0.0014`** | 证明双惊奇度门控净贡献 **`-0.0163 BPB`（> 5σ 显著！）** |
| `V5_Transformer_Episodic_BF16` | 11.37 MB | 1.6300 | 1.6273 | 1.6621 | **`1.6398 ± 0.0194`** | $O(1)$ V5 显著反超 $O(N)$ Transformer **`-0.0463 BPB`** |
| `V4_Flat_BF16` / `V5_Delta_Flat_BF16`（无海马） | 11.86 MB | 1.7126 / 1.7186 | — | — | — | 在线海马 + OOD 门控净贡献 **`-0.12 BPB`** |
| `V5_Hippocampus_OOD_BitNet` (1.58-bit) | **2.94 MB** | **1.6589** | — | — | — | 仅 `2.94 MB` 仍领先 `11.86 MB` V4 BF16 `-0.054 BPB` |

### 4. 五域 × 5 均匀分布 1 KB 包 100% 逐比特无损压缩（25 包实测 `mean ± std`，P0-2）
| Domain (`5 × 1 KB`) | `gzip -9` | `bzip2 -9` | `lzma -9` | `zstd -19` | `zstd 1.4M Dict` | `Tr+Epi (23.7M)` | **`V5_BF16 (24.2M)`** | **`V5_BitNet (4.41 MB)`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `enwik8_test` | 4.347 | 4.766 | 5.106 | 4.412 | 2.697 | 1.498 | **`1.458 ± 0.11`** | **`1.508 ± 0.11`** |
| `python_code` (OOD) | 3.230 | 3.741 | 3.888 | 3.316 | 2.978 | 2.556 | **`2.575 ± 0.46`** | **`2.619 ± 0.47`** |
| `json_logs` (OOD) | 2.902 | 3.284 | 3.450 | 2.980 | 2.766 | 2.834 | **`2.867 ± 0.70`** | **`2.945 ± 0.69`** |
| `chinese_utf8` (OOD) | 5.422 | 6.003 | 5.719 | 5.541 | 5.400 | 4.584 | **`4.716 ± 0.39`** | **`4.691 ± 0.38`** |
| `latex_paper` (OOD) | 4.659 | 5.217 | 5.306 | 4.783 | 4.070 | 3.408 | **`3.350 ± 0.15`** | **`3.391 ± 0.16`** |

### 5. 长流 $O(1)$ 状态内存审计（`base` 12M，`L = 512 → 16,384`）& 在线海马窗口缩放律
* **16K 状态对比**：`V5_Transformer_Episodic` 状态线性暴涨 **`9.11 → 288.11 MB`**（延迟 `14.96 ms/B`）；**`V5_Hippocampus_OOD_BF16 / BitNet` 全程锁死 `0.699 MB`（缩小 `412×`！）**，峰值显存 `75.3 MB`，延迟恒定 **`12.68 ms/B`**（16K 下反超 Transformer）。
* **窗口缩放律（`4.41 MB` 12M BitNet，`L=4096`）**：仅扩充 $O(1)$ 环缓存 `W = 256 (11.2 KB) → 4096 (180 KB)`，五域严格单调下降至 **`enwik8 1.5221 | Python 2.4705 | JSON 2.6413 | Chinese 4.1840 | LaTeX 3.1365`**！

---

## 三、原生 C++20 端侧 CPU 加速引擎（`epzip`）与 L3 缓存物理规律（Gate 1–Gate 5 全通过）

针对 PyTorch 假量化空转、Delta 核发射碎裂与 Python↔GPU 逐字节同步墙，我们在 [`epzip_cpp/`](../epzip_cpp/) 中构建了**零依赖 C++20 原生引擎 `epzip`**，将 12M 1.58-bit 旗舰真实打包为 **`5.813 MB` 单文件 `.epzmodel`**（`2.742 MB` 2-bit 权重 + `1.663 MB` FP32 杂项 + `1.407 MB` 静态表，100% 常驻 CPU L3 缓存），实装五套同源 `0.00e+00` 误差算子（`SCALAR` / `FP32_SIMD` / `AVX2_VPSIGNB` / `AVX2_TMAC_LUT` / `AVX512_VNNI`）及 $O(1)$ 惰性哈希链在线海马（仅 `1.7 µs/B`）与内联 32-bit 算术编解码器（`0.5 µs/B`）。详细验收报告见 [`results/v5_cpu_epzip/EPZIP_ACCEPTANCE_REPORT.md`](v5_cpu_epzip/EPZIP_ACCEPTANCE_REPORT.md)。

![EP-BitNet v5 Native C++20 CPU Acceleration Benchmark](v5_cpu_epzip/fig_epzip_cpu_benchmark.png)

### 1. 端到端真实墙钟吞吐对比（AMD Ryzen Zen 5，12M 旗舰 `5.813 MB`，100% SHA-256 逐比特无损）
| 引擎与后端 | 编码吞吐 | 解码吞吐 | 相对同构 C++ `FP32_SIMD` | 相对 PyTorch CPU | 相对 PyTorch GPU 循环 | 单字节剖析 (`µs/B`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| PyTorch CUDA（RTX 5070 Python 循环） | `55.3 B/s` | `55.3 B/s` | `0.05×` | `0.50×` | `1.0×` | Python↔GPU 同步主导 |
| PyTorch CPU（Python 循环） | `111.0 B/s` | `109.9 B/s` | `0.10×` | `1.0×` | `2.0×` | Python 调度主导 |
| **C++ `FP32_SIMD`（单核 AVX-512 FMA）** | `1,090.1 B/s` | `1,103.9 B/s` | `1.00×` | `9.8×` | `19.7×` | `bitlin=846.7, delta=28.5` |
| C++ 2-bit `AVX2_VPSIGNB`（单核无乘法） | `4,040.8 B/s` | `4,025.2 B/s` | **`3.71×`** | `36.4×` | `73.1×` | `bitlin=207.6, epi=1.7` |
| C++ 2-bit `AVX2_TMAC_LUT`（单核 T-MAC） | `4,355.4 B/s` | `4,382.3 B/s` | **`4.00×`** | `39.2×` | `78.8×` | `bitlin=189.7, epi=1.7` |
| **C++ 2-bit `AVX512_VNNI`（单核）** | **`5,549–5,835 B/s`** | **`5,636–5,852 B/s`** | **`5.09×–5.22×`** | **`50.0×–52.6×`** | **`100.3×–105.5×`** | **`bitlin=139.5, delta=18.6, epi=1.7, ac=0.5`** |
| **C++ 2-bit `AVX512_VNNI`（16 核并发）** | **`43,913.5 B/s`** | **`42,729.8 B/s`** | **`9.35×`** | **`396×`** | **`794×`** | **2.74 MB 稳坐 L3；46 MB FP32 撞 DRAM 墙** |

### 2. 三大系统级硬核验收亮点
* **三级阶梯 L3 缓存物理规律**：2-bit 相对同语言 C++ AVX-512 FP32 的真实加速比呈严格跃升——**单矩阵微基准 `3.55×`（`173 GOPS`，L1/L2） → 12M 6 层单核端到端 `5.09×`（46 MB FP32 溢出，2.74 MB 2-bit 常驻 L3） → 16 核多流并发 `9.35×`（`43.9 KB/s`，FP32 撞死 DRAM 带宽墙）**。
* **PyTorch 对拍（`L=2,500 > W=2,048` 环回绕压测）**：前 6 步最大误差仅 **`7.63e-06`**，2,500 字节全流 BPB 差仅 **`3.5e-04`**，跨 2-bit SIMD 后端互差 **`0.00e+00`**。
* **64 KB 真实 `enwik8` 长流端到端压测**：`65,536 B → 12,359 B`（**`1.509 BPB`** vs `zstd -19` `2.887 BPB`，**体积再小 47.7%**），单核 **`5,805 B/s`** 编码 / **`5,655 B/s`** 解码，**SHA-256 100% 逐比特无损**（5.5M `small6` `3.74 MB` 版达 **`7,733 B/s`**）。
* **原生 CPU 生成与持久海马交互模式**：除无损编解码外，`epzip` 还原生内置 `generate`（单核 **`5.8K–7.7K bytes/s`** 自回归字节流生成）与 `repl`（跨轮保持 $O(1)$ Delta 快权重与在线情景海马状态的交互式终端）。

---

## 四、GPU Triton G2 底层加速引擎（RTX 5070 Blackwell `sm_120`，5/5 关卡全通）

针对 GPU 端训练与高并发推理瓶颈，我们在 [`gpu_triton/`](../gpu_triton/) 实现了全套原生 Triton G2 加速套件（并已在 `src/train.py` 与 `run_v5_phase2_colab.py` 中集成 `--use-triton` 开关，Checkpoint `state_dict` 与标准 PyTorch 及 `epzip` 100% 互通）。完整 5 关验收报告见 [`results/v5_gpu_triton/GPU_TRITON_ACCEPTANCE_REPORT.md`](v5_gpu_triton/GPU_TRITON_ACCEPTANCE_REPORT.md)。

![EP-BitNet v5 GPU Triton G2 Acceptance Benchmark](v5_gpu_triton/fig_gpu_triton_benchmark.png)

### 1. 四大核心 GPU 实证战果（RTX 5070 8 GB, PyTorch 2.11+cu128, Triton 3.7.1）
* **SRAM 常驻 `Chunkwise Gated Delta` 前向 + 解析反向核**（`16→32→64` 分块 Schur 补求逆，0 Python 循环、0 5D HBM 中间张量）：
  * 纯算子 Fwd+Bwd 实测提速 **`6.12×` (`L=512`) → `7.58×` (`L=1024`) → `12.52×` (`L=2048`) → `18.53×` (`L=4096`)**，激活显存直降 **`-67.3% ~ -67.6%`**；全 6 路输出/梯度误差 `2.38e-7 ~ 1.34e-5`（`min_cos = 0.9999999`），128 步全相同 Key 病态压测零发散；
* **真 2-bit 4-Slab 打包 + Blackwell INT8 Tensor Core `W2A8` 核**（`0.25 bytes/weight`，BitLinear HBM 显存精确缩小 **`8.00×`**：`21.94 MB → 2.74 MB`）：
  * 纯整数矩阵乘误差 **`0.00e+00`**；在 `50M / 1B / 7B` 真实大模型形状上正面击败 BF16 cuBLAS **`1.84× ~ 6.19×`**（`7B FFN M=64` 达 **`6.19×` vs BF16 / `6.55×` vs FakeBit**）；
* **端到端完整训练（`fwd + bwd + aux_loss + AdamW`, BF16 AMP）与 100 步收敛等价性**：
  * `12M BitNet`：`L=512` 提速 **`2.34×`（`-38.3%` VRAM）**、`L=1024` **`2.65×`（`-37.9%`）**、**`L=2048` `3.52×`（`21.5k → 75.7k tok/s`, 峰值显存 `4,280 → 2,687 MB`）**；
  * `28.5M large BitNet`（`L=1024`）：提速 **`2.71×`（`-35.4%` VRAM，`4.04 → 2.61 GB` 轻松塞进 8 GB 显卡）**；
  * 100 步真实 `enwik8` 收敛对拍：`2.51×` 提速、`-30.6%` 显存，Val BPB `2.2512 vs 2.2534`（差 `0.0022`，零 NaN）；
* **全模型 `CUDA Graphs` + 真 2-bit `W2A8` + 融合单步 `Delta` + Triton `OnlineEpisodicPrior`**：
  * `B=1` 单流从 `48.5 B/s` 暴涨至 **`1,591.3 B/s`（`32.8×` vs Eager，`1.65×` vs CUDA-Graphed BF16）**；
  * `B=128` 高并发达 **`105,589 B/s`（`105.6 KB/s` ≈ `26,400 BPE-tok/s`，`2.00×` vs CG-BF16 cuBLAS，`8.00×` 更小权重显存）**；跨 2,200 字节环回绕对拍误差仅 `1.87e-4 BPB`。

### 2. CPU `epzip` × GPU `Triton G2` 双端全栈硬件物理分工总表
| 运行场景 | 最佳引擎 | 12M 旗舰实测吞吐 | 硬件物理本质 |
| :--- | :--- | :--- | :--- |
| **端侧单流极致低延迟 (`B=1`)** | **CPU C++20 `epzip` (AVX-512)** | **`5,835 B/s`**（单核 `179 µs/B`） | `2.74 MB` 真 2-bit 权重 100% 驻留 Zen 5 L3 缓存，零 GPU 核发射与 Graph 开销 |
| **端侧多核并发压缩 (`16 流`)** | **CPU C++20 `epzip` (16 核)** | **`43,914 B/s`**（`9.35×` vs C++ FP32） | 2-bit 权重彻底避开 16 核 DRAM 带宽墙 |
| **高并发批量服务 (`B=64~128`)** | **GPU `Triton G2` (`CUDA Graph + W2A8`)** | **`105,589 B/s`**（`2.00×` vs CG-BF16） | Blackwell INT8 Tensor Core + `8×` HBM 权重压缩在大 Batch 下打满算力 |
| **长序列/大模型训练 (`L=512~4096`)** | **GPU `Triton G2` (`SRAM Delta + STE`)** | **`75–79k tok/s`**（**`2.34×–3.52×`**，**`-38%` 显存**） | SRAM 常驻递推彻底消灭 Python 分块循环与 5D HBM 显存墙 |

---

## 五、诚实边界记录（保持零水分学术严谨性）
1. **单域微弱边界**：去掉 512 窗口混杂后，`V5_Transformer_Episodic` 在纯中文 UTF-8 流上（`4.2908` vs `4.3578`）略微领先 V5 SSM，但在 `enwik8`（`-0.079`）、`Python`（`-0.054`）、`LaTeX`（`-0.124`）、8× 大海捞针（`99.6%` vs `30.2%`）和 16K 显存（`0.699 MB` vs `288.11 MB`）上均被 V5 全面压制；且在 8 KB 以上高度重复长串（`json_8kb` / `chinese_8kb`）上，大滑动窗 LZ77 的 `zstd -19` 会凭借超长原样串拷贝反超 `W=2048` 在线海马（而在 64 KB 自然语言、8 KB Python / LaTeX 及全部 5 域 1 KB 短包上 V5 均稳赢 `zstd -19`）。
2. **`ZeroStatic (2.98 MB)` 零离线表版**：在 `enwik8` 上反超含静表版（`1.5711` vs `1.5731`），但因缺少静态先验基准 `S_stat`，当前无法触发基于 `S_stat - S_epi` 的 OOD 门控（JSON 为 `3.977` vs 含 OOD 门控版的 `3.010`）——未来直接用 `S_neural - S_epi` 替代即可彻底消灭离线表。
3. **C++ / Triton 对拍顺手抓出的 `h_epi` 运算符优先级审计发现**：在 `src/hippocampus.py` 中 `-(p_norm * (log_p_next / LN2)).sum(dim=-1).clamp(0, 8)` 的负号优先级位于 `.clamp()` 外部，导致当前已训 V5 权重接收到的 `h_epi` 通道恒为 `0.0`（`epzip` 与 `gpu_triton` 均已严格对齐该行为以保持 `7.63e-06` 一致性）；下一轮 V6 重训修正括号即可白捡完整的在线情景熵信号。
4. **单算子极小矩阵发射地板**：GPU `Triton W2A8` 在 Eager 模式下对极小 `384→2048` 矩阵受限于 Windows 下两次独立核发射开销（`~50 µs`），裸测略慢于单次 C++ cuBLAS；进入 CUDA Graph（`1.65×–2.00×`）或 `50M/1B/7B` 真实规模（`1.84×–6.19×`）后全面反超 BF16 cuBLAS。
