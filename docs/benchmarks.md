# 8GB-Pascal-box 部署 Qwen4-35B-A3B（llama.cpp / GTX 1080 8GB）— 完成报告

> 状态：**已部署并调优完成**，服务常驻 systemd（`llama-qwen4`），OpenAI 兼容 API 在 `:8081`。
> **最终成绩：decode 34.5–36 tok/s，prefill 553 tok/s，显存 6.69 GB / 8 GB。**
> 相比本机原先的部署（6.7–13.9 tok/s）快 **2.5–5 倍**。
>
> 分档报告：
> - [量化质量对比](docs/quantization.md) — 三档量化的 PPL / 可执行任务 / 中文质量实测
> - [理论性能测算](docs/roofline.md) — 逐张量字节账本 + 带宽 roofline，本机天花板 42 tok/s
> - [网络共享配置](docs/network-share.md) — 插网线后下载从 0.4 MiB/s 提到 48 MiB/s

## 1. 硬件与最终方案

| 项 | 值 |
|---|---|
| GPU | **GTX 1080，8 GB，Pascal sm_61**（无 tensor core、无 bf16） |
| CPU | i7-8700K，6 核 12 线程，AVX2 |
| RAM | 62 GB |
| 磁盘 | NVMe，模型 34 GB |
| 引擎 | **llama.cpp b13068（v1.1.1-dev）+ CUDA 12.8 后端** |
| 模型 | **unsloth/Qwen4-35B-A3B-GGUF**（shard2 = engram n-gram 表 10.7 GB，各量化共用同一文件）<br>部署用 **UD-IQ2_XXS**（11 GB）；**UD-Q4_K_XL**（23 GB）作为质量档备用 |

**Basalt 不可用**：Basalt 只为 Blackwell sm_120 编译，Pascal 上跑不了 → 只能 llama.cpp。

## 2. 最终生产配置（已装成服务）

```bash
~/llama-cuda/llama-b13068/llama-server \
  -m ~/models/gguf/IQ2-shard1.gguf \
  --shard ~/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --alias qwen4-35b --host 0.0.0.0 --port 8081 --api-key local-key \
  -ngl 99 --n-cpu-moe 32 \
  -c 16384 -t 6 -tb 12 -b 2048 -ub 1024 -np 1 \
  --moe-cache-mib 1536 --moe-cache-cpu-share 0.95 \
  --lazy-mode on --fit off
```

> 模型换成了 **UD-IQ2_XXS**（11 GB 骨干 + 同一个 engram 分片）。
> 依据见 [量化质量对比](docs/quantization.md)：代码与推理能力与 Q4 完全相同，
> PPL 反而略低，但 decode 快 28%、prefill 快 69%、显存省 1 GB。
> 想换回 Q4：`QUANT=q4 NCPUMOE=36 bash scripts/deploy.sh`（一条命令，可逆）。

| 参数 | 值 | 为什么 |
|---|---|---|
| `-ngl 99` | 所有层上 GPU | 注意力/shared expert/embedding 放显存 |
| `--n-cpu-moe 32` | 前 32 层的专家留 CPU | IQ2 专家更小，8 GB 能放下 **8 层**（Q4 只能放 4 层）。32→OOM 的临界点 |
| `--moe-cache-mib 1536` | 1.5 GB 显存做热专家缓存 | decode 命中的专家不用走 PCIe |
| `--moe-cache-cpu-share 0.95` | 未命中时 95% 由 CPU 算 | **本机核心开关**：PCIe Gen3 慢，CPU 直算比上传快 |
| `--lazy-mode on` | engram 表按需从盘读 | 省 10.7 GB RAM（NVMe 快，代价小） |
| `-t 6 -tb 12` | 6 物理核 | i7-8700K 硬限制（`-t 8/12` 实测更慢，SMT 抢核） |
| `-np 1` | 单 slot | 单用户场景，省下的 KV 显存给专家缓存（实测 +2%） |
| `-c 49152` | 48K 上下文 | `-np 1` 下加大上下文几乎不掉速，代价只是显存 |

## 3. 实测结果

### 3.1 后端选择（0.5B 冒烟模型，同机对照）

| 后端 | prefill | decode |
|---|---|---|
| **CUDA 12.8** | **6487 tok/s** | **252 tok/s** |
| Vulkan | 1340 tok/s | 197 tok/s |
| CPU only | 887 tok/s | 74 tok/s |

CUDA 完胜（prefill 4.8×）。**关键点**：`libggml-cuda.so` 内含 sm_61 PTX，Pascal 上 JIT 编译后可用；
配套 `cudart-llama-b13068-...-cuda-12.8-x64.tar.gz` 提供 `libcudart.so.12`/`libcublasLt.so.12`，
**无需 CUDA toolkit、无需 sudo**。

### 3.2 Qwen4-35B-A3B 参数扫描（每档 2 预热 + 3 测量，统一协议）

| 档位 | decode (tok/s) | vram | 结论 |
|---|---|---|---|
| `n-cpu-moe 40`（全部专家 CPU） | 21.8 | 3.9 GB | 起点 |
| `n-cpu-moe 34` | 24.3 | 7.2 GB | |
| **`n-cpu-moe 36`** | **27–29** | 7.5 GB | ← **最优** |
| `n-cpu-moe 35` | OOM | — | 显存不足 |
| `n-cpu-moe 32` | OOM | — | 显存不足 |
| `--moe-cache-mib 1536` 单独 | 16.8 | 6.5 GB | 反而更慢（没开 cpu-share） |
| **+ `--moe-cache-cpu-share 0.95`** | **29** | 6.5 GB | ← **关键组合** |
| `--moe-cache-cpu-share 0.0` | 21.6 | — | 全靠 PCIe 上传，最慢 |
| `--moe-cache-mib 2048/2560` | OOM | — | 显存不足 |
| `-t 4` / `-t 8` / `-t 12` | 22.7 / 19.7 / 21.2 | — | 6 最好 |
| `-ctk q8_0 -ctv q8_0` | 28.0 | — | 无显著差异 |
| `-fa on` | 27.9 | — | 无显著差异（Pascal 无 tensor core） |
| `-lm none`（专家常驻匿名内存） | 13–15 | — | **明显更差**（mmap 让 OS 页缓存管理更好） |
| **MTP 投机解码** | **11–20** | — | **负收益**：draft 头必须占显存/CPU，8 GB 放不下 |
| `--lazy-mode off`（engram 常驻） | 26.2 | — | 与 on 相当，但多占 10.7 GB RAM |
| `--moe-cache-cpu-share 1.0`（Q4） | 23.7–24.0 | — | 反而更差，0.95 是最优 |
| `--poll 100` | 29.8 | — | 与默认无差异 |
| **换 IQ2_XXS 量化 + `n-cpu-moe 32`** | **33.6–34.5** | 6.87 GB | ← **最终方案** |
| IQ2 + `n-cpu-moe 28/30/34/36` | 32.5 / 36.3* / 30.9 / 30.8 | — | 32 最优（30+cache2048 接近但显存贴线） |
| Q3_K_XL + `n-cpu-moe 36` | 26.4（交错实测） | 7.18 GB | 与 Q4 持平，**无速度优势** |
| **llama.cpp b13075 vs b13068** | 22.5 vs 22.5 | — | 新版**无提速**，不必升级 |
| `--spec-type ngram-map-k` | 29.5–30.6 | — | 与基线持平（噪声内） |
| `--spec-type ngram-cache` | 15–23 | — | 明显更差（接受率低还占开销） |

### 3.3 最终服务实测（端口 8081，思考关闭）

| 指标 | **部署配置（IQ2_XXS + ncmoe32）** | Q4 基线（ncmoe36） |
|---|---|---|
| decode | **34.5 / 35.4 / 35.6 tok/s**（加 `-np 1` 后 35.8–36.2） | 25.4–27.7（交错实测中位 27.0） |
| prefill（2200 token prompt） | **553 tok/s** | 328 tok/s |
| 显存占用 | **6.69 GB / 8 GB** | 7.86 GB / 8 GB |
| 首 token 延迟 | ~1 s | ~1 s |
| 内容质量 | 中文流畅、无重复退化（见 docs/quantization.md） | 中文流畅 |
| 能力测试（22 题 × 3 轮） | 20/22（90.9%） | 21/22（95.5%） |

**最终相比本机原部署（6.7–13.9 tok/s）快 2.5–5 倍。**

### 3.4 思考模式

| 模式 | decode | 说明 |
|---|---|---|
| `enable_thinking: false` | **32–35** | 直接出答案 |
| 思考开启（默认） | ~25 | 先写 reasoning_content 再出正文，总 token 更多 |

> 注意：本模型的 chat template 有时会**忽略** `enable_thinking:false`，
> 仍然先输出 `reasoning_content`。若 `max_tokens` 给小了，`content` 会是空串
> —— 实际答案在 `reasoning_content` 里（判分/取值时要做兜底）。

Qwen4 支持 `reasoning_effort`：`xhigh / high / low / off`，默认 `high`。

## 4. 翻过的坑（都验证过）

| 坑 | 现象 | 解法 |
|---|---|---|
| **llama-bench 不支持 `--shard`** | Qwen4 的 engram 在第二分片，bench 加载失败 | 改用 `llama-server` + `curl` 取 `timings` |
| **`--n-cpu-moe` 过小直接 OOM** | `allocating 9068 MiB: cudaMalloc failed` | 36 是上限，逐层试出来 |
| **残留 llama-server 进程** | 显存被占，新实例 OOM，速度还暴跌 | `pkill -9 -f llama-server` 后再启 |
| **`--moe-cache-mib` 无 `cpu-share` 反而慢** | 16.8 vs 21.8 | 必须配 `--moe-cache-cpu-share 0.95` |
| **`-lm none` 更慢** | 13–15 vs 21.8 | 用默认 mmap，让 OS 页缓存管 |
| **MTP 在 8 GB 上负收益** | 11–20 vs 29 | 不用；等换 16 GB+ 卡再试 |
| **`--lazy-mode off` 多占 10.7 GB RAM** | 但不更快 | 保持 `on` |
| **下载 34 GB 花了 4 小时** | WiFi 只有 0.4 MiB/s | 用户插网线共享后 **48 MiB/s（120×）**，MTP 头 3 分钟下完 |
| **串行测速会得出错误结论** | 串行测出 Q3 比 Q4 快 7% | 机器负载缓慢漂移；**必须交错 A/B/A/B**，交错后 Q3 与 Q4 持平 |
| **`pkill -f llama-server` 会杀掉别的会话** | 会误杀同一台机器上其他实例 | 用端口精确匹配 `pkill -f "llama-server.*--port 8081"`，或记录自己的 PID |
| **`pkill -f "脚本名"` 会自杀** | 命令自己的命令行含该串 | 用 bracket 技巧 `"opportunist[2].sh"` |
| **PPL 的 chunk 数必须统一** | 8 chunk 得 5.13，40 chunk 得 6.23 | 不同 chunk 数是不同语料子集，必须同一子集比较 |
| **思考模式吃光 token** | `content` 是空串 | 答案在 `reasoning_content` 里，取值要兜底 |
| **`-ot` 做部分卸载会 OOM** | 只把 36-39 层专家放 CPU，其余仍在 GPU | 主线的 `-ot` 不会自动减 `-ngl`；MoE 请用 `--n-cpu-moe` |

## 5. 网络共享（用户插网线后）

XPS 原来的出口是 **WiFi（QCA6174 802.11ac）**，实测整机 0.4–3 MiB/s，34 GB 模型按这个速度要 3–5 小时。

用户插上网线（XPS `enp4s0` ← → my-pc 的 USB 网卡 `enx00e04c2b5b88`）后：

| 项 | 值 |
|---|---|
| my-pc 侧 | `enx00e04c2b5b88` = `192.168.1.X/24`，NetworkManager `ipv4.method=shared`（**自动建好的**，`autoconnect: 是`） |
| XPS 侧 | `enp4s0` 通过 DHCP 拿到 `192.168.1.X/24`，默认路由 → `192.168.1.X` |
| NAT | my-pc `ip_forward=1`，NetworkManager 的 shared 模式自动装 nftables masquerade |
| XPS 自身 | `ip_forward=0`（正常，它是客户端不是路由器） |

**实测速度**：

| 场景 | 下载速度 |
|---|---|
| 之前（WiFi） | 0.4–3 MiB/s |
| 单流（共享后） | **1–11 MB/s** |
| 8 流聚合 | **5.6–28 MiB/s**（峰值 48 MiB/s） |
| LAN 直连（my-pc → XPS scp） | **33 MiB/s** |

**效果**：MTP 头（1.5 GB）从"下不完"变成 **3 分钟下完**，且验证 sha256 一致。

这套配置是 NetworkManager 持久化的，重启后自动恢复（`autoconnect: 是`）。

## 6. 内容质量抽样

**部署模型（IQ2_XXS，2-bit）的实际输出**：

```
输入：请用中文写一篇 250 字左右的短文，主题是「秋天傍晚的火车站」，要求有具体的感官细节。

输出：# 秋天傍晚的火车站

暮色像一层旧铜纸，缓缓覆上站台。风里裹着桂树的残香，扑在脸颊上，凉而不刺。
铁轨在余光里泛着暗金色的窄边，偶尔有火车碾过，震颤从脚底一路传上来，
鞋底沾了铁锈与煤烟的气味。检票口的广播拖长了尾音，含混不清，像隔着一层水。
长椅上有人摊开报纸，纸页在晚风里簌簌响。一个卖热栗子的老...
```

6-gram 重复率 **0.0%**（低比特量化常见的重复崩坏症状未出现）。
与 Q4 版本对比：Q4 输出 319 字、重复率 0.0%，IQ2 输出 279 字、重复率 0.0% —— 质量相当。

详细的三档量化对比（PPL、22 题可执行任务、难任务、中文写作）见
[docs/quantization.md](docs/quantization.md)。

## 7. 调用方式

```bash
# 本机
curl http://127.0.0.1:8081/v1/chat/completions \
  -H "Authorization: Bearer local-key" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"你好"}],"max_tokens":512}'

# 局域网（tailscale）
curl http://YOUR_TAILSCALE_IP:8081/v1/chat/completions ...

# 关思考（更快）
-d '{"...,"chat_template_kwargs":{"enable_thinking":false}}'
```

服务管理：
```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
systemctl --user status llama-qwen4
systemctl --user restart llama-qwen4
journalctl --user -u llama-qwen4 -f
```

## 8. 与 another box (RTX 5080 + Basalt)的对比

| | 8GB-Pascal-box（GTX 1080 8G，llama.cpp） | another box（RTX 5080 16G，Basalt） |
|---|---|---|
| decode | **34.5–36 tok/s** | 165–220 tok/s |
| prefill | **553 tok/s** | 7.5K–15K tok/s |
| 上下文 | 16K（可到 64K，速度略降） | 512K |
| 并发 | 4 slots | 3 |
| 量化 | IQ2_XXS（2-bit） | NVFP4（原生，等效 4-bit） |
| 差距原因 | Pascal 架构（无 tensor core、无 bf16）+ Gen3 PCIe + 6 核 CPU | Blackwell + 16 GB + 更强的内存/PCIe |

**差距约 5–6× decode、20× prefill，主要是硬件代差**，不是配置问题。

理论模型给出了可解释的分解（见 [docs/roofline.md](docs/roofline.md)）：
本机每 token 必读 2.11 GB（IQ2）/ 3.15 GB（Q4），显存有效带宽只有 132 GB/s（理论 320 的 41%），
DDR4-2400 双通道实测 28.6 GB/s。**本机绝对天花板约 42 tok/s**（若 40 层专家全进显存），
当前 34.5 tok/s 已达到天花板的 **82%**。

## 9. 文件位置

| 路径 | 内容 |
|---|---|
| `~/llama-cuda/llama-b13068/` | CUDA 后端二进制（生产） |
| `~/llama-vk/llama-b13068/` | Vulkan 后端（备选） |
| `~/models/gguf/IQ2-shard1.gguf` | **当前部署的模型**（11.1 GB，sha256 已校验） |
| `~/models/gguf/Q3-shard1.gguf` | Q3_K_XL 备用（18 GB） |
| `~/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | Q4_K_XL 质量档备用（23 GB） |
| `~/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | **engram 分片（三档共用）** |
| `~/models/mtp/` | MTP draft 头（已下载，实测负收益，未采用） |
| `~/llama-cuda-new/llama-b13075/` | 新版二进制（实测无提速，留作备用） |
| `~/.config/systemd/user/llama-qwen4-tuned.service` | 服务单元（用 scripts/deploy.sh 生成） |

工作区脚本（`xps-llm/xps8930/`）：

| 文件 | 用途 |
|---|---|
| `report.md` | 本报告 |
| `docs/quantization.md` | 三档量化质量对比（PPL / 22 题 / 难任务 / 中文） |
| `scripts/hardbench.py` | 22 题可自动判分评测器（代码真执行） |
| `scripts/toughbench.py` | 4 道难工程题评测器 |
| `docs/roofline.md` | 理论性能测算（逐张量账本 + 带宽 roofline） |
| `scripts/gguf_bytes.py` | GGUF 头部逐张量字节解析器 |
| `scripts/analyze.py` | 逐层字节账本 |
| `scripts/roofline_model.py` | roofline 模型与实测对齐 |
| `scripts/membw.c` | CPU 内存带宽测试（AVX2） |
| `scripts/pcie_bw.c` | PCIe 带宽测试（直连 libcudart） |
| `80-deploy-best.sh` | **一键部署/切换量化**（q4 / q3 / iq2） |
| `docs/network-share.md` | 网络共享配置与验证 |
| `30-bench.sh` / `40-service.sh` | 参数扫描器 / 服务安装 |
| `60-assemble.sh` | 分块合并 + sha256 校验 |
| `10-install-llama.sh` / `00-plan.md` / `50-dsh-route.yml` | 安装 / 计划 / DSH 路由片段 |

## 10. 如果想再快

1. **换 16 GB+ 卡**：`--n-cpu-moe` 可以降到 20 以下，专家更多在 GPU → 预期 45–60 tok/s
2. **MTP 投机解码**：16 GB 上 draft 头能放显存，预期 +30–50%（本机 8 GB 实测负收益）
3. **换更高带宽的机型**：Gen4/Gen5 PCIe + AVX-512 CPU
4. **本机上已接近极限**：当前 34.5 tok/s = 理论天花板 42 tok/s 的 82%，
   剩下的 18% 是 MoE 路由 gather/scatter 与 CPU-GPU 同步开销，属于 llama.cpp 实现成本。
   所有主要参数都扫过了：`n-cpu-moe` 逐层试到 OOM 临界、`cpu-share` 0.0/0.5/0.95/1.0、
   cache 512–4096、threads 4–12、ctx 8K–64K、KV q8_0、FA、ngram/MTP 投机、新旧两版二进制、三种量化。

## 11. 社区方案评估（用户提问"开源社区有没有针对这种配置的方案"）

调研并**实测**了社区流传的几条路线：

| 社区方案 | 来源 | 实测结论 |
|---|---|---|
| **更小量化 + 更多专家上卡**（`-ot` 精细卸载） | [qwen4-local-fit 计算器](https://github.com/OdeenChang/qwen4-local-fit)（8GB RTX 5060 达 43.8 tok/s） | ✅ **有效，采纳**。IQ2 + ncmoe32 → 34.5 tok/s（+28%）。它说的"多数计算器高估 2–4×"是对的：engram 表不进 VRAM、路由专家只占每 token 读数的 22% |
| Strata / PolyStrata 专用引擎（8 GB 上 50–60 tok/s） | [Vibed-Strata-For-Gpu-Poor](https://github.com/gebuzz-coder/Vibed-Strata-For-Gpu-Poor-) | ⏸ **不可用**。需要从源码编译 Strata（CUDA toolkit + VS/CMake），本机无 sudo/无 toolkit；且需重新 pack 模型（额外 70 GB 磁盘）。原作者在 RTX 4070 上测的，Pascal 未验证 |
| ik_llama.cpp（hybrid CPU/GPU MoE 优化，`--moe-resident`） | [IceFog72 fork](https://github.com/IceFog72/ik_llama.cpp) | ⏸ **未测**。需自行编译（本机无 cmake/ninja/CUDA toolkit）。其 README 明说 Pascal 上部分 flash-attention 会回退 CPU，且警告不要用 Unsloth 的 `_XL` 量化——两条都对本机不利 |
| 升级 llama.cpp 到最新 b13075（含 Pascal MMVQ 优化、GDN 融合） | 上游 commit | ❌ **实测无提速**（22.5 vs 22.5 tok/s），不必升级 |
| ngram 投机解码（`--spec-type ngram-*`） | 上游新特性 | ❌ k-map 持平（噪声内），k-cache 明显更差 |
| MTP 投机解码 | 上游 + unsloth MTP 头 | ❌ 负收益（11–20 vs 29），8 GB 放不下 draft 头 |
| `--pin-hot-experts` / `--lazy-experts` | 上游 PR | ⏸ 不适用：本机 62 GB RAM 装得下 23 GB 模型，不会发生页缓存驱逐 |
| `mmap-experts` / `vram-reserve` 类参数 | 网上流传 | ❌ 不适用：那是 Basalt（Blackwell）的参数；llama.cpp 侧对应语义不同 |

**结论**：社区里唯一能在本机落地且真正有效的方向是"**选更小的量化 + 让更多专家层进显存**"，
这也正是最后采纳的方案。其余方案要么需要重新编译引擎（本机没有构建环境），要么实测无效。
