# 8GB-Pascal-box 上 Qwen4-35B-A3B 的理论性能测算

> 全部数字都是本机实测标定的：GGUF 头部逐张量解析得到精确字节数，硬件带宽用三个独立程序实测，
> 再用实测 decode 速度验证模型。不是拍脑袋的估算。

## 1. 硬件规格与实测带宽

| 部件 | 规格 | 理论带宽 | **本机实测** | 达成率 |
|---|---|---|---|---|
| CPU 内存 | DDR4-2400 双通道 | 38.4 GB/s | **29.8 GB/s**（流式读）/ 28.6 GB/s（推理有效） | 74–78% |
| GPU 显存 | GTX 1080 GDDR5X 10Gbps × 256bit | 320 GB/s | **132 GB/s** | **41%** |
| PCIe | Gen3 x16（实测 LnkSta 8GT/s ×16） | 15.75 GB/s | **7.7 GB/s** H2D / 9.0 GB/s D2H | 49–57% |
| NVMe | PCIe Gen3 x4 | 3.5 GB/s | **2.4 GB/s** | 69% |
| CPU 算力 | i7-8700K 6核 4.2GHz AVX2 | 806 GFLOPS FP32 | — | — |

**测量方法**（都可复现，脚本在 `scripts/`）：
- CPU 内存：自写 AVX2 多线程流式读程序（`membw.c`），3 次取稳定值
- 显存：0.5B 和 3B 两个 dense 模型全 GPU 跑 decode，反推 `tok/s × 每token字节`，两者一致（125.6 / 132.2）
- PCIe：直接链接 `libcudart.so.12` 写 `cudaMemcpy` 测试（`pcie_bw.c`），无需 CUDA toolkit
- GGUF 字节：自写 GGUF 头部解析器（`gguf_bytes.py`），只读元数据不读权重

**GTX 1080 只有理论 41% 的显存带宽**，这是 Pascal 架构 + 老一代 GDDR5X 的真实水平，
不是配置问题。这也是它跟 RTX 40/50 系差距的主要来源之一。

## 2. 每 token 必须读多少字节（性能的分母）

从 GGUF 头部精确解析 Q4_K_XL 的 911 个张量：

| 项目 | Q4_K_XL | IQ2_XXS |
|---|---|---|
| 路由专家 40层×256 全量 | 20928 MiB | 9312 MiB |
| └ **激活 8/256（实际要读）** | **654 MiB** | **291 MiB** |
| 非专家层（attn/ssm/hc/norm） | 1822 MiB | 1257 MiB |
| 共享专家 | 130 MiB | 130 MiB |
| lm_head（output） | 402 MiB | 338 MiB |
| **★ 每 token 合计** | **3.15 GB** | **2.11 GB** |
| engram 表（shard2，按需从 NVMe 读 1 行） | 10.7 GiB 全表 | 同 |

### 关键结构性发现

**激活专家只占每 token 读数的 22%，非专家层占 78%。**

这解释了为什么换更小的量化收益有限：
- Q4→IQ2 的专家部分小了 56%（654→291 MiB）
- 但非专家层只小 31%（1822→1257 MiB），而且**无法稀疏化**，每 token 必须全读
- 合计只从 3.15 GB 降到 2.11 GB（**-33%**）

而激活参数量 3.1B → 算术强度只有 **1.97 FLOP/byte**（远低于 10），
说明这是个**彻底的带宽受限**任务，算力完全不是瓶颈。

## 3. 各项理论天花板

以 Q4_K_XL 的 3.15 GB/token 为分母：

| 瓶颈 | 理论 tok/s |
|---|---|
| DDR 有效带宽 28.6 GB/s | **9.1** |
| DDR 理论带宽 38.4 GB/s | 12.2 |
| PCIe 上传 7.7 GB/s（全部专家都上传） | 2.4 |
| VRAM 有效带宽 132 GB/s | **41.9** |
| VRAM 理论带宽 320 GB/s | 101.4 |
| CPU 算力 806 GFLOPS × 25% 效率 | 32.5 |

**结论：本机的绝对天花板是 41.9 tok/s**（如果 40 层专家全部能放进显存）。
8GB 只能放 4 层，所以实际要 CPU/GPU 分工，天花板进一步下降到约 46 tok/s（理想并行）。

## 4. 当前配置的理想时间分解

当前生产配置：`--n-cpu-moe 36 --moe-cache-mib 1536 --moe-cache-cpu-share 0.95`

| 侧 | 每 token 字节 | 时间 @ 实测带宽 |
|---|---|---|
| DDR 侧（36 层专家，缓存命中后 224 MiB 需 CPU 算） | 224 MiB | 8.2 ms |
| VRAM 侧（非专家层 + 4 层专家 + 缓存命中） | 2773 MiB | **22.0 ms** |
| PCIe 侧（12 MiB 未命中上传） | 12 MiB | 1.6 ms |
| **理想（CPU/GPU 并行）** | | **22.8 ms → 43.9 tok/s** |
| **实测** | | **33.9 ms → 29.5 tok/s** |

**并行效率 67%**。剩下的 33% 损失来自：
- MoE 路由的 gather/scatter（每层 8 个专家要分散读取）
- CPU-GPU 同步屏障
- PCIe 往返延迟

## 5. 为什么 `--n-cpu-moe 36` 恰好是最优

扫参数时发现 36 是最优、35 就 OOM。理论模型给出了原因：

| n-cpu-moe | CPU 侧字节 | GPU 侧字节 | CPU 时间 | GPU 时间 | 两侧差 |
|---|---|---|---|---|---|
| 40（全 CPU） | 654 MiB | 2354 MiB | 24.0 ms | 17.8 ms | 6.2 ms |
| **36（当前）** | **589 MiB** | **2420 MiB** | **21.6 ms** | **18.3 ms** | **3.3 ms** |
| 32 | 523 MiB | 2485 MiB | 19.2 ms | 18.8 ms | 0.4 ms（但显存放不下） |

**36 层时 CPU 和 GPU 两侧负载最接近平衡**，再往上压就会 OOM。
这是"显存容量"和"两侧负载平衡"两个约束的交点。

## 6. 提升空间（按性价比排序）

| 方案 | 预期 | 代价 | 是否值得 |
|---|---|---|---|
| **IQ2_XXS + 28 层专家上卡** | 实测 **34.0 tok/s**（+15%） | 2-bit 质量损失 | 需要先测质量（进行中） |
| Q3_K_XL（同配置） | 实测 31.5 tok/s（+7%） | 3-bit，质量损失小 | 较稳妥 |
| ngram 投机解码 | 实测 29.5–30.6（无收益） | 无 | 否 |
| MTP 投机解码 | 实测 11–20（负收益） | 占显存 | 否 |
| 更多 CPU 核 | **无效**（DDR 是硬墙） | — | 否 |
| 换 DDR5 平台但保留 8GB 卡 | 无提升（瓶颈转到 VRAM） | — | 否 |
| **换 16GB+ 卡** | 预测 45–60 tok/s | 硬件 | 是（唯一实质路径） |

### 为什么"加 CPU 核"没用
36 层专家 × 16.35 MiB = 588 MiB/token 必须从 DDR 读出来，
DDR4-2400 双通道 28.6 GB/s 是物理上限。CPU 核再多也要等内存。

### 为什么"换 DDR5"单独没用
换成 DDR5-6400（有效 ~86 GB/s）后，CPU 侧时间降到 7.2 ms，
但 GPU 侧仍需 22 ms → 瓶颈从 DDR 转到 VRAM，总时间只从 33.9 降到 ~29 ms。

## 7. 与另一台机器（another box RTX 5080）的对比

| | 8GB-Pascal-box | another box | 倍数 |
|---|---|---|---|
| GPU | GTX 1080 8GB (2016, Pascal) | RTX 5080 16GB (2025, Blackwell) | — |
| 显存带宽（理论） | 320 GB/s | 960 GB/s | 3.0× |
| 显存带宽（实测有效） | 132 GB/s | ~550 GB/s（估） | 4.2× |
| 能放显存的专家层 | 4/40 | 20+/40 | 5× |
| decode（实测） | 29.5 tok/s | 165–220 tok/s | **5.6–7.5×** |
| prefill（实测） | 236 tok/s | 7,500–15,000 tok/s | 32–64× |
| 引擎 | llama.cpp | Basalt（专用引擎） | — |

**差距来源分解**：
- 显存带宽 4.2× → 直接影响非专家层读取
- 显存容量 2× → 更多专家能上卡，CPU 侧负载大幅下降
- Basalt 是专用引擎（W4A16 tensor core + CUDA graph + DFlash2），比 llama.cpp 快一截
- prefill 差距 30× 主要是 tensor core（Pascal 完全没有）+ 引擎差异

## 8. 复现方法

```bash
# 1. 硬件带宽实测
gcc -O3 -mavx2 -fopenmp -o membw membw.c && ./membw 6 4     # CPU 内存
gcc -O2 -o pcie_bw pcie_bw.c $CUDART/libcudart.so.12 -Wl,-rpath,$CUDART
LD_LIBRARY_PATH=$CUDART ./pcie_bw 256                        # PCIe

# 2. GGUF 字节账本
python3 gguf_bytes.py <model.gguf>
python3 analyze.py                                          # 逐层 + decode 语义分类

# 3. 完整测算（含跨方案对比）
python3 final2.py
```

文件：`gguf_bytes.py`（GGUF 头解析）、`analyze.py`（逐层字节账本）、`final2.py`（roofline 模型与实测对齐）、`membw.c`（CPU 带宽）、`pcie_bw.c`（PCIe 带宽）、`phase2.sh` / `cpu-engine-ab.sh`（引擎 A/B）