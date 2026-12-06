# EP-BitNet v4 Fair Multi-Packet Bit-Exact Lossless Compression Benchmark

- **20 uniformly-spaced 1 KB test packets** across the entire 5 MB `enwik8` Test split (`exact_lossless=True` verified on every packet)

- Plus **8 KB contiguous test block** (`offset=96,000,000`; Transformers chunked at trained `L=512` RoPE window, Linear-SSMs run in one continuous `O(1)` stream)

| Codec | 20×1 KB Mean Bytes | 20×1 KB BPB (mean ± std) ↓ | 8 KB Contiguous Bytes | 8 KB Contiguous BPB ↓ |
|:---|---:|---:|---:|---:|
| **gzip9** | 491.4 B | **3.8395 ± 0.9641** | 3863 B | **3.7725** |
| **bzip2_9** | 549.8 B | **4.2953 ± 0.9803** | 3735 B | **3.6475** |
| **lzma9** | 581.2 B | **4.5406 ± 1.0697** | 3872 B | **3.7812** |
| **zstd19_dict110KB** | 357.8 B | **2.7949 ± 0.6061** | 2986 B | **2.9160** |
| **zstd19_dict1.4MB** | 332.2 B | **2.5957 ± 0.5353** | 2672 B | **2.6094** |
| **Pure_Compact_Prior** | 323.5 B | **2.5277 ± 0.5615** | 2440 B | **2.3828** |
| **V4_B0_Transformer** | 213.1 B | **1.6645 ± 0.4255** | 1766 B | **1.7246** |
| **V4_B0_Plus_AntiShadow** | 202.0 B | **1.5777 ± 0.3984** | 1708 B | **1.6680** |
| **V4_B1_LinearSSM** | 218.2 B | **1.7051 ± 0.4643** | 1736 B | **1.6953** |
| **V4_MoD_NoDeltaT_BitNet** | 228.1 B | **1.7824 ± 0.4310** | 1798 B | **1.7559** |
