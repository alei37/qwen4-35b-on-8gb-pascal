# Strata 在 8GB-Pascal-box（GTX 1080 8GB）上的实测

> 用户问的"atrata"——**没有叫 atrata 的推理框架**。我按上下文最可能指的是 **Strata**
> （[Niko1221/Strata](https://github.com/Niko1221/Strata)，之前调研社区方案时提到过的那个
> 低显存专用引擎），于是直接装到 XPS 上做了实测。若你指的是别的，告诉我名字我再查。

## 结论先说

**Strata 能在这台 GTX 1080 上跑起来**（官方文档写的是"建议 12GB 以上"，实际 8GB 也能跑），
**但 decode 比现在的 llama.cpp 配置慢**：

| 指标 | Strata（Q4_K_XL） | 本会话 llama.cpp（Q4） | 本会话 llama.cpp（IQ2，当前部署） |
|---|---|---|---|
| decode 中位数 | **24.9 tok/s** | 27.0 | **33.6–34.5** |
| decode 波动范围 | 19.4–33.1（8 次） | 稳定 | 稳定 |
| prefill（2200 token） | **617 tok/s** | 328 | 553 |
| 显存 | 7.64 GB | 7.86 GB | 6.69 GB |
| 上下文 | 16K | 16K | 16K |

**唯一赢的地方是 prefill（+88% vs llama.cpp Q4）**。如果你的用法是"塞一篇长文档，只回很短",
Strata 有优势；日常对话/写代码，现在的配置更快。

## 为什么 decode 反而慢

Strata 引擎日志里的关键数字：

```
decode expert cache hit rate: 78.3% (41207 hits / 52635 lookups)
asynchronous adaptive tier: 878 rounds, 19957 experts swapped in, 37.8 ms per round
```

Strata 的思路是**把专家流式搬过 PCIe 进显存**；本会话的配置是**把专家留在内存里用 CPU 直接算**。
这台机器的实测带宽：

- PCIe Gen3 x16 H2D：**7.7 GB/s**
- DDR4-2400 双通道：**28.6 GB/s**

内存比 PCIe 快 **3.7 倍**，所以"CPU 直接算"胜出——这正是之前 roofline 分析里
`--moe-cache-cpu-share 0.95` 比"上传到 GPU 算"快的原因，同一套物理规律。

Strata 自带的调参器也确认了没有优化空间：

```
Tuning result: already fastest. Your computer already runs at its best with the standard settings.
```

## 安装过程（都成功，记下来备查）

```bash
# 1) 装 Terminal（用户空间，不需要 sudo，92 MB）
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
export PATH="$HOME/.local/bin:$PATH"

# 2) 直接复用已有的 Unsloth GGUF，不用重新下模型
strata launch --family qwen4-35b-a3b --model ud-q4_k_xl \
  --model-path ~/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --vision off --tune skip --context 16384 --access local --port 8099 \
  --thinking off --yes --no-tui
```

- 首次会**单独下载 1192 MB 的「Qwen4 专用引擎」**（下载速度约 1.5–3 MB/s，用了 ~20 分钟）
- 安装位置 `~/.local/share/strata`（当前占 463 MB + 引擎），模型文件原地使用
- 启动成功：`{"service":"strata","model":"qwen4-35b-a3b-ud-q4_k_xl","max_context":16384}`
- 把 `--vision off` 去掉会多下 0.9 GB 的图片读取器

## 需要注意的坑

1. **Pascal 是实验性支持**。官方支持列表只写 RTX 20/30/40/50；GTX 10 系走单独的
   CUDA 12 引擎（`-DSTRATA_EXPERIMENTAL_SM60=ON`），文档明说"实验性、社区贡献"。
2. **有已知的 Pascal + Qwen4 bug**：[Issue #8210](https://github.com/Niko1221/Strata/issues/8210)
   （2026-12-04）报告 GTX 1080 Ti 上跑 Qwen4-35B-A3B 会 `verify: timed out`，
   25 分钟里崩 5 次，每次 503 约 1.5 分钟，**同一张卡跑 llama.cpp 正常**。
   我这次短测（~15 分钟）没复现，但不确定。
3. **8 GB 太紧**：第一次重启时因为别的进程占了 4.4 GB 显存，直接 OOM
   （`native dense upload blk.38.ssm_out.weight: out of memory`）。必须是独占。
4. **它不接受任意 GGUF**：`--family qwen4-35b-a3b` 只认 Strata 自己的包和
   UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS 三种，我现有的 IQ2_XXS 用不了。
5. 文档里 Pascal 的实测数据都是 **P40（24 GB）**：IQ3_S decode 37–38 tok/s、prompt 255 tok/s。
   P40 有 24 GB 显存能装更多专家，所以比 8 GB 的 1080 快，别直接照搬。

## 建议

- **日常用：保持现在的 llama.cpp（IQ2 + ncmoe32，34–36 tok/s）**，不换。
- **如果你是"长文档 + 短回答"**：Strata 的 617 tok/s prefill 值得试，可以把
  `strata launch ... --port 8081` 起在另一个端口按需切换。但要注意上面的稳定性风险。
- 想清理掉：`strata launch --stop`，然后 `rm -rf ~/.local/share/strata ~/.local/bin/strata ~/.local/state/strata`
  （我还留着一份没删，方便你对比）。