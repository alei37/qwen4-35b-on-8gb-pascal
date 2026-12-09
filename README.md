# Qwen4-35B-A3B on an 8 GB Pascal GPU: 35 tok/s

在 2016 年的 GTX 1080（8 GB，Pascal sm_61）上跑 Qwen4-35B-A3B（35B 总参数 / 3B 激活的 MoE），
decode 34–36 tok/s，prefill 553 tok/s，占用 6.69 GB 显存。

下面是把它调到这个速度的完整记录：每个参数为什么这么设，几组量化的实际能力差异，
以及一批在这类机器上试过但没有用的方案。

English: running Qwen4-35B-A3B on a GTX 1080 (8 GB, Pascal sm_61) at 34–36 tok/s decode.
On this class of machine the routed experts belong in system RAM, computed by the CPU:
DDR4 measures 28.6 GB/s here against 7.7 GB/s over PCIe Gen3 x16. Sweeps, quality numbers
and a roofline model follow.

## 结果

decode 34–36 tok/s。夜间挂机 6 小时采样 74 次，均值 34.8，区间 28.3–36.9，没有一次失败。
prefill 在 2200 token 的 prompt 上是 553 tok/s。显存 7.3 GB / 8 GB，上下文 128K（58K token 的 prompt 实测 335 tok/s prefill、16 tok/s decode；30K 填满时 20.7 tok/s）。

同一台机器上几种跑法的对比：

| 方案 | decode | prefill | 备注 |
|---|---|---|---|
| llama.cpp + IQ2_XXS，专家 CPU 直算（本方案） | 34–36 | 553 | 当前部署 |
| llama.cpp + Q4_K_XL，专家 CPU 直算 | 27.0 | 328 | 质量最高，慢 25% |
| Strata 0.2.29 + Q4_K_XL | 24.9（19–33） | 617 | 专家走 PCIe，decode 慢但 prefill 快 |
| Basalt + Blackwell 卡（另一台机器，作参照） | 165–220 | 7500–15000 | 硬件代差 |

## 硬件

| 部件 | 规格 |
|---|---|
| GPU | GTX 1080，8192 MiB，Pascal sm_61。没有 tensor core，没有 bf16 |
| CPU | i7-8700K，6 核 12 线程，AVX2，全核 4.0–4.3 GHz |
| 内存 | 62 GB DDR4-2400 双通道 |
| 磁盘 | NVMe |
| 总线 | PCIe Gen3 x16 |
| 系统 | Linux，无 sudo、无 CUDA toolkit、无编译器工具链 |

## 配置

```bash
LD_LIBRARY_PATH=$HOME/llama-cuda/cudart-llama-b13068-bin-ubuntu-cuda-12.8-x64 \
$HOME/llama-cuda/llama-b13068/llama-server \
  -m $HOME/models/gguf/IQ2-shard1.gguf \
  --shard $HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --alias qwen4-35b --host 0.0.0.0 --port 8081 --api-key local-key \
  -ngl 99 --n-cpu-moe 32 \
  -c 131072 -t 6 -tb 12 -b 2048 -ub 1024 -np 1 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --moe-cache-mib 256 --moe-cache-cpu-share 0.95 \
  --lazy-mode on --fit off
```

| 参数 | 为什么 |
|---|---|
| `-ngl 99` | 注意力、shared expert、embedding 放显存 |
| `--n-cpu-moe 32` | 前 32 层的路由专家留在 CPU。8 GB 最多只能放 8 层专家，32 是逐层试出来的 OOM 临界点 |
| `--moe-cache-mib 256` | 256 MB 显存做热专家缓存。128K 上下文下显存很紧，把缓存让给 KV 更划算 |
| `--moe-cache-cpu-share 0.95` | 没命中时 95% 交给 CPU 算。这一个开关决定了整台机器的速度，原因见下一节 |
| `-t 6 -tb 12` | 用 6 个物理核。`-t 8` 和 `-t 12` 都更慢，SMT 会抢核 |
| `-np 1` | 只留一个 slot，省下的 KV 显存给专家缓存，快 2% |
| `--lazy-mode on` | engram 表按需从盘读，省 10.7 GB 内存，NVMe 够快 |
| `-c 131072 -ctk q8_0 -ctv q8_0 -fa on` | 128K。KV 压成 q8 后每 1K token 只占约 13 MB。30K 上下文填满时 decode 20.7 tok/s（f16 KV 的 48K 配置是 23.8），58K 填满时 16.2。再往上到 256K 要把 `--n-cpu-moe` 提到 39、batch 缩到 512，prefill 会掉到 175 tok/s，不划算 |

模型用 `unsloth/Qwen4-35B-A3B-GGUF` 的两分片格式。shard2 是 10.7 GB 的 engram 表，
所有量化档共用同一个文件，换量化只要换 shard1。

## 专家该放内存还是搬进显存

这个决定比调参重要得多。先量带宽：

| 通道 | 实测 | 理论 | 达成率 |
|---|---|---|---|
| DDR4-2400 双通道 | 28.6 GB/s | 38.4 | 74% |
| GPU 显存 | 132 GB/s | 320 | 41% |
| PCIe Gen3 x16 H2D | 7.7 GB/s | 15.75 | 49% |
| NVMe | 2.4 GB/s | 3.5 | 69% |

MoE 每生成一个 token 要读的权重，大头是专家。两条路：

一条是把专家放内存，需要时搬过 PCIe 进显存算，Strata 和多数 offload 实现走的是这条路，
上限就是 7.7 GB/s。

另一条是专家留在内存，CPU 直接算，只把激活值搬过 PCIe。本方案走这条，上限是 28.6 GB/s。

内存比 PCIe 快 3.7 倍，所以第二条快。这也是为什么 `--moe-cache-cpu-share 0.0`（全上传给 GPU 算）
只有 21.6 tok/s，而 `0.95` 能到 29 以上。显存那 132 GB/s 看着高，但只覆盖到能放进显存的那部分。

顺带一提，显卡标称 320 GB/s、实测只有 132，这是 Pascal 老架构在这个工作负载下的实际到达率，
不是测错了。

## 三档量化的实际能力差异

用 22 道能自动判分的题测的，其中 10 道代码题会把生成的代码真的跑起来对断言，
7 道多步推理，5 道严格指令遵循。每档跑 3 轮，结果完全一致。

| 量化 | 大小 | 代码 | 推理 | 指令 | 总分 | PPL | decode |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 23 GB | 10/10 | 7/7 | 4/5 | 21/22 (95.5%) | 6.2287 | 27.0 |
| UD-Q3_K_XL | 18 GB | 10/10 | 7/7 | 3/5 | 20/22 (90.9%) | 6.0083 | 26.4 |
| UD-IQ2_XXS | 11 GB | 10/10 | 7/7 | 3/5 | 20/22 (90.9%) | 6.0069 | 33.6–36 |

代码和推理三档完全打平。唯一的差别是同一道题「用恰好 15 个汉字描述春天」：
Q4 给 15 个，Q3 给 12 个，IQ2 给 11 个。低位量化伤的是这种严格计数约束，不是理解能力。

Q3 和 IQ2 表现一模一样，说明质量衰减发生在 Q4 掉到 Q3 这一步，再往下不再掉。
所以 Q3 没必要用：质量和 IQ2 一样，速度却慢 25%。

IQ2 的 PPL 还比 Q4 低 3.6%，逐 chunk 系统性偏低，跑了 3 轮都一样。
猜是 Unsloth 的 UD 动态量化对每一档用了不同的 imatrix 和逐张量位宽分配。
PPL 低不代表能力更强，但它至少说明 IQ2 没有出现语言模型层面的退化。

方法和数据在 [docs/quantization.md](docs/quantization.md)。

## 天花板在哪

GGUF 头部能逐张量读出每层的字节数，不用加载权重。算下来每生成一个 token 要读
2.11 GB（IQ2）或 3.15 GB（Q4）。路由专家只占其中 22%，剩下 78% 是非专家层，
这部分稀疏不掉，所以换更小的量化收益有限。

按实测带宽算，这台机器（假设专家能全部塞进显存）的上限大约 42 tok/s。
现在跑 34.5，是上限的 82%。剩下那 18% 是 MoE 路由的 gather/scatter 和 CPU-GPU 同步开销，
属于实现成本，参数调不出来。

推导过程见 [docs/roofline.md](docs/roofline.md)。

## 试过但没用的方案

| 方案 | 结果 |
|---|---|
| llama.cpp b13075（带 Pascal MMVQ 优化） | 22.5 vs 22.5，没有差别 |
| ngram 投机解码 | k-map 持平，k-cache 明显更差 |
| MTP 投机解码 | 11–20 vs 29，负收益。8 GB 放不下 draft 头 |
| `-fa on`（16K 时） | 没有差别，Pascal 没有 tensor core。但 128K 下必须开，量化 KV 依赖它 |
| `-lm none` | 13–15，明显更差。默认的 mmap 交给页缓存更合适 |
| `--poll 100` | 和默认一样 |
| 换 16 核 CPU | 没用，DDR 是硬墙 |
| 更小的量化 + 更多专家上卡 | 有用，就是现在的方案 |
| Strata | decode 更慢，prefill 快 88%。见 [docs/strata-eval.md](docs/strata-eval.md) |

## 复现

```bash
# 部署（会写一个 systemd user unit）
QUANT=iq2 NCPUMOE=32 CACHE=1536 NP=1 bash scripts/deploy.sh

# 逐参数扫描
bash scripts/bench-sweep.sh

# 先量带宽，决定走哪条路
gcc -O3 -mavx2 -o membw scripts/membw.c && ./membw
gcc -O3 -o pcie_bw scripts/pcie_bw.c -lcudart && ./pcie_bw

# 质量评测（代码题会真的执行断言）
QBASE=http://127.0.0.1:8081 QKEY=local-key python3 scripts/hardbench.py iq2
```

需要的模型文件：

```
unsloth/Qwen4-35B-A3B-GGUF  UD-Q4_K_XL-00002-of-00002.gguf   # engram 分片，所有量化共用
unsloth/Qwen4-35B-A3B-GGUF  UD-IQ2_XXS-00001-of-00002.gguf   # 当前部署用的骨干
```

## 目录

| 文件 | 内容 |
|---|---|
| [docs/benchmarks.md](docs/benchmarks.md) | 完整调优记录、参数扫描表、踩过的坑 |
| [docs/quantization.md](docs/quantization.md) | 三档量化的 PPL、可执行任务、中文写作对比 |
| [docs/roofline.md](docs/roofline.md) | 逐张量字节账本和带宽 roofline |
| [docs/strata-eval.md](docs/strata-eval.md) | Strata 在同机上的实测 |
| [docs/network-share.md](docs/network-share.md) | 用另一台机器给这台共享网络 |
| `scripts/` | 部署、扫描、评测、带宽测试脚本 |

## 这套结论能用在哪

适用于「老卡 + 大内存 + MoE 模型」的组合。先量一下两个带宽再决定策略：

```
DDR 带宽  vs  PCIe 带宽 × (需要搬运的专家字节 / CPU 直算的字节)
```

PCIe 4.0 x16 约 25 GB/s，5.0 约 50 GB/s，那种机器上结论会反过来，流式搬运更划算。
所以先测带宽，别照抄参数。

## LICENSE

MIT
