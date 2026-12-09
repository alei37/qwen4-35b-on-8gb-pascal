# Qwen4-35B-A3B on an 8 GB Pascal GPU: 35 tok/s

**在 2016 年的 GTX 1080（8 GB，Pascal sm_61）上跑 35B 的 MoE 模型，decode 34–36 tok/s。**

不是"能跑起来"，而是已经被逐项调优到接近这台机器理论上限的 82%。
这个仓库记录了完整的调优过程、每个参数为什么这样选、以及哪些流行方案在这类机器上**实测无效**。

> **English abstract** — Running Qwen4-35B-A3B (35B total / 3B active MoE) on a 2016-era
> GTX 1080 (8 GB, Pascal sm_61) at **34–36 tok/s decode / 553 tok/s prefill**. The key insight is
> counter-intuitive: on this class of machine you should *not* stream experts over PCIe into VRAM —
> you should keep them in system RAM and compute them on the CPU, because DDR4 (28.6 GB/s measured)
> is 3.7× faster than PCIe Gen3 x16 (7.7 GB/s measured). Includes a full parameter sweep, an
> executable-code quality benchmark across three quantization levels, and a bandwidth roofline model.

---

## 结果

| 指标 | 值 |
|---|---|
| decode | **34–36 tok/s**（夜间 74 次采样均值 34.8，区间 28.3–36.9，0 次错误） |
| prefill（2200 token prompt） | **553 tok/s** |
| 显存 | 6.69 GB / 8 GB |
| 上下文 | 16K |
| 理论天花板 | 42 tok/s（当前达到 **82%**） |

对比（同一台机器）：

| 方案 | decode | prefill | 说明 |
|---|---|---|---|
| **本配置**（llama.cpp + IQ2 + CPU 算专家） | **34–36** | **553** | 当前方案 |
| llama.cpp + Q4_K_XL + CPU 算专家 | 27.0 | 328 | 质量最高，慢 25% |
| [Strata](https://github.com/Niko1221/Strata) 0.2.29 + Q4_K_XL | 24.9（波动 19–33） | 617 | 专家走 PCIe，decode 更慢但 prefill 更快 |
| 单张 Blackwell 卡 + Basalt（对照） | 165–220 | 7500–15000 | 硬件代差，不是配置问题 |

## 硬件

| 项 | 值 |
|---|---|
| GPU | GTX 1080，8192 MiB，Pascal **sm_61**（无 tensor core、无 bf16、无原生 FP16 累加） |
| CPU | i7-8700K，6 核 12 线程，AVX2，全核 ~4.0–4.3 GHz |
| RAM | 62 GB DDR4-2400 双通道 |
| 磁盘 | NVMe |
| 总线 | PCIe Gen3 x16 |
| 系统 | Linux，无 sudo、无 CUDA toolkit、无编译器工具链 |

## 最终配置

```bash
LD_LIBRARY_PATH=$HOME/llama-cuda/cudart-llama-b13068-bin-ubuntu-cuda-12.8-x64 \
$HOME/llama-cuda/llama-b13068/llama-server \
  -m $HOME/models/gguf/IQ2-shard1.gguf \
  --shard $HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --alias qwen4-35b --host 0.0.0.0 --port 8081 --api-key local-key \
  -ngl 99 --n-cpu-moe 32 \
  -c 16384 -t 6 -tb 12 -b 2048 -ub 1024 -np 1 \
  --moe-cache-mib 1536 --moe-cache-cpu-share 0.95 \
  --lazy-mode on --fit off
```

每条参数的理由：

| 参数 | 值 | 为什么 |
|---|---|---|
| `-ngl 99` | 所有层的非专家权重上 GPU | 注意力 / shared expert / embedding 放显存 |
| `--n-cpu-moe 32` | 前 32 层的路由专家留 CPU | 8 GB 显存放不下多少专家；32 是逐层试出来的 OOM 临界点。31/33 都明显更慢 |
| `--moe-cache-mib 1536` | 1.5 GB 显存做热专家缓存 | decode 命中的专家不用走 PCIe |
| **`--moe-cache-cpu-share 0.95`** | 未命中时 95% 由 CPU 直接算 | **本机最关键的一个开关**，见下文 |
| `-t 6 -tb 12` | 6 物理核 | `-t 8/12` 实测更慢（SMT 抢核） |
| `-np 1` | 单 slot | 省下的 KV 显存给专家缓存，+2% |
| `--lazy-mode on` | engram 表按需从盘读 | 省 10.7 GB RAM，NVMe 够快 |
| `-c 16384` | 16K 上下文 | 32K 掉 12%，64K 掉 30% |

模型是 `unsloth/Qwen4-35B-A3B-GGUF` 的两分片结构：**shard2 是 10.7 GB 的 engram 表，所有量化档共用同一个文件**；
换量化只需要换 shard1。

## 为什么是「CPU 算专家」而不是「流式搬进显存」

这是这个仓库最核心的一条，也是反直觉的地方。实测这台机器的四条带宽：

| 通道 | 实测 | 理论 | 达成率 |
|---|---|---|---|
| DDR4-2400 双通道 | **28.6 GB/s** | 38.4 | 74% |
| GPU 显存 | 132 GB/s | 320 | **41%**（Pascal 老架构的实际到达率） |
| PCIe Gen3 x16 H2D | **7.7 GB/s** | 15.75 | 49% |
| NVMe | 2.4 GB/s | 3.5 | 69% |

MoE 的每 token 计算里，专家权重占读数的大头。两条路：

- **Strata / 传统 offload 路线**：专家放内存，按需搬过 PCIe 进显存 → 受 7.7 GB/s 限制
- **本配置路线**：专家留内存，CPU 直接算，只把激活值搬过 PCIe → 受 28.6 GB/s 限制

**内存比 PCIe 快 3.7 倍**，所以 CPU 直算胜出。这解释了为什么
`--moe-cache-cpu-share 0.0`（全上传 GPU 算）只有 21.6 tok/s 而 `0.95` 有 29+。

## 量化能力差异（实测，不是道听途说）

用 **22 道可自动判分的题**（10 道代码题会真的执行断言、7 道多步推理、5 道严格指令遵循），
每档跑 3 轮：

| 量化 | 大小 | 可执行代码 | 多步推理 | 指令遵循 | 总分 | PPL | decode |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 23 GB | 10/10 | 7/7 | **4/5** | **21/22 (95.5%)** | 6.2287 | 27.0 |
| UD-Q3_K_XL | 18 GB | 10/10 | 7/7 | 3/5 | 20/22 (90.9%) | **6.0083** | 26.4 |
| UD-IQ2_XXS | 11 GB | 10/10 | 7/7 | 3/5 | 20/22 (90.9%) | **6.0069** | **33.6–36** |

三个值得注意的结论：

1. **代码和推理能力三档完全打平**。唯一差异是同一道题：「用恰好 15 个汉字描述春天」——
   Q4 给 15 个 ✓，Q3 给 12 个 ✗，IQ2 给 11 个 ✗。也就是说低比特量化损失的是**严格计数类约束**，
   不是理解能力。
2. **Q3 和 IQ2 表现完全相同** → 质量衰减发生在 Q4→Q3 之间，再往下不再下降。
   所以 **Q3 被 IQ2 完全支配**（同质量但慢 25%）。
3. **IQ2 的 PPL 反而比 Q4 低 3.6%**，且逐 chunk 系统性偏低、3 轮复现。
   推测是 Unsloth 的 UD 动态量化对每一档用了不同的 imatrix 和逐张量位宽分配。

详细方法和数据见 [docs/quantization.md](docs/quantization.md)。

## 理论天花板

GGUF 头部可以逐张量解析出每层的字节数（不用读权重）。结果是：

- 每生成一个 token 必须读 **2.11 GB**（IQ2）/ **3.15 GB**（Q4）
- 其中路由专家占 22%，**非专家层占 78% 且无法稀疏化**——这是换更小量化收益有限的根因
- 用实测带宽算 roofline：Roofline 给出的上限 42 tok/s 包含 CPU 算专家的部分，
  若 40 层专家全部进显存则上限也是约 42 tok/s
- 当前 34.5 tok/s = 天花板 82%，剩下的 18% 是 MoE 路由的 gather/scatter 与 CPU-GPU 同步开销，
  属于实现成本，参数调不出来

完整推导见 [docs/roofline.md](docs/roofline.md)。

## 哪些流行方案实测无效（省你时间）

| 方案 | 结果 |
|---|---|
| 最新 llama.cpp（b13075，含 Pascal MMVQ 优化） | ❌ 22.5 vs 22.5，无提速 |
| ngram 投机解码 `--spec-type ngram-*` | ❌ k-map 持平，k-cache 明显更差 |
| MTP 投机解码 | ❌ 11–20 vs 29，**负收益**（8 GB 放不下 draft 头） |
| `-fa on` / `-ctk q8_0` | ❌ 无显著差异（Pascal 无 tensor core） |
| `-lm none`（专家常驻匿名内存） | ❌ 13–15，明显更差（mmap + 页缓存更好） |
| `--poll 100` | ❌ 与默认无差异 |
| 加到 16 核 CPU | ❌ DDR 是硬墙，核多无用 |
| 更小量化 + 更多专家上卡 | ✅ **唯一有效**，就是本仓库的方案 |
| Strata（低显存专用引擎） | ⚠️ decode 更慢，但 prefill 快 88%，见 [docs/strata-eval.md](docs/strata-eval.md) |

## 复现

```bash
# 1) 部署（会写 systemd user unit）
QUANT=iq2 NCPUMOE=32 CACHE=1536 NP=1 bash scripts/deploy.sh

# 2) 逐参数扫描
bash scripts/bench-sweep.sh

# 3) 带宽实测（决定该走 CPU 直算还是 PCIe 搬运）
gcc -O3 -mavx2 -o membw scripts/membw.c && ./membw
gcc -O3 -o pcie_bw scripts/pcie_bw.c -lcudart && ./pcie_bw

# 4) 质量评测（代码题会真的执行）
QBASE=http://127.0.0.1:8081 QKEY=local-key python3 scripts/hardbench.py iq2
```

需要的模型文件：

```
unsloth/Qwen4-35B-A3B-GGUF  UD-Q4_K_XL-00002-of-00002.gguf   # engram 分片，所有量化共用
unsloth/Qwen4-35B-A3B-GGUF  UD-IQ2_XXS-00001-of-00002.gguf   # 当前部署用的骨干
```

## 目录

| 路径 | 内容 |
|---|---|
| [docs/benchmarks.md](docs/benchmarks.md) | 完整调优记录：参数扫描表、踩过的坑 |
| [docs/quantization.md](docs/quantization.md) | 三档量化的 PPL / 可执行任务 / 中文质量对比 |
| [docs/roofline.md](docs/roofline.md) | 逐张量字节账本 + 带宽 roofline |
| [docs/strata-eval.md](docs/strata-eval.md) | Strata 引擎在同机上的实测对比 |
| [docs/network-share.md](docs/network-share.md) | 用另一台机器给这台共享网络的配置 |
| `scripts/` | 部署、扫描、评测、带宽测试脚本 |

## 适用性

这套结论适用于**任何"老卡 + 大内存 + MoE 模型"**的组合，核心公式是：

```
若 DDR 带宽 > PCIe 带宽 × (每 token 需搬运的专家字节 / 每 token CPU 直算的字节)
    → 应该用 CPU 直算专家
```

对 PCIe 4.0/5.0 的机器结论会反过来（PCIe 4.0 x16 约 25 GB/s，5.0 约 50 GB/s），
那时流式搬运才划算。所以**先测带宽再选策略**，别照抄参数。

## License

MIT（如果你要用，改一下这里的版权人即可）。