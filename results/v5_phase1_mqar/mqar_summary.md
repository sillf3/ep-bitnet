# V5-Hippocampus Bench 1: Cross-Delimiter Byte-MQAR, State Overwrite & 4x Length Extrapolation

Trained strictly at `L=256` (`K=24` pairs, `<k>=<v>` -> `<k>:<v>` cross-delimiter, 25% key overwrite), zero fine-tuning at `L=512 / 1024`.

| Model | Packed Size | Train Time | In-Len `L=256` | Overwrite `50%` | 2x Extrap `L=512` | 4x Extrap `L=1024` | Verbatim `L=512` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V4_B0_Transformer` | 3.85 MB | 40.9s | **6.6%** | **4.6%** | **6.0%** | **4.8%** | 5.1% |
| `V4_B1_LinearSSM` | 3.87 MB | 87.0s | **1.5%** | **1.7%** | **1.6%** | **1.9%** | 1.2% |
| `V5_DeltaSSM_Pure` | 3.87 MB | 179.2s | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 6.5% |
| `V5_Hippocampus_BF16` | 3.98 MB | 222.6s | **100.0%** | **99.7%** | **99.9%** | **99.7%** | 3.8% |
| `V5_Hippocampus_BitNet` | 0.69 MB | 301.1s | **99.8%** | **98.8%** | **99.5%** | **98.7%** | 19.3% |
