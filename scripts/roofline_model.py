#!/usr/bin/env python3
"""Qwen4-35B-A3B @ 8GB-Pascal-box 性能理论测算（修正单位 + 实测标定）"""
import sys, re, collections
sys.path.insert(0,'$HOME')
from gguf_bytes import parse
MiB = 2**20
def h(n): return f"{n/MiB:8.1f} MiB"

# ═══ 实测带宽 ═══
BW = dict(ddr=28.6, ddr_stream=29.8, ddr_th=38.4, vram=132.2, vram_th=320.0,
          pcie=7.7, pcie_th=15.75, nvme=2.4)

def ledger(path, label):
    meta, ts = parse(path)
    b = collections.defaultdict(float)
    for name, dims, ty, off, nb in ts:
        n = name
        if "token_embd" in n:                   b["embed"] += nb
        elif "per_layer_token_embd" in n:       b["engram"] += nb
        elif "nextn" in n:                      b["mtp"] += nb
        elif "_exps" in n and "shexp" not in n: b["routed"] += nb
        elif "shexp" in n:                      b["shared"] += nb
        elif re.search(r"blk\.\d+\.", n):       b["dense"] += nb
        else:                                   b["head"] += nb
    act = b["routed"]*8/256
    fixed = b["dense"] + b["shared"] + b["head"]
    return dict(label=label, **b, act=act, fixed=fixed, per_tok=act+fixed,
                per_layer=b["routed"]/40, act1=b["routed"]/40*8/256)
Q4  = ledger("$HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf","Q4_K_XL")
IQ2 = ledger("$HOME/models/gguf/IQ2-shard1.gguf","IQ2_XXS")

def sched(q, n_gpu_exp, ddr, vram, pcie=7.7, overlap=True):
    """专家在 GPU 的层数 → 两侧字节与时间"""
    n_cpu = 40 - n_gpu_exp
    v_bytes = q["fixed"] + q["act1"]*n_gpu_exp        # GPU 每 token 读
    c_bytes = q["act1"]*n_cpu                          # CPU 每 token 读
    t_v = v_bytes/(vram*1e9)*1e3
    t_c = c_bytes/(ddr*1e9)*1e3
    t = max(t_c, t_v) if overlap else t_c+t_v
    return dict(t_c=t_c, t_v=t_v, t=t, tps=1000/t, v=v_bytes, c=c_bytes,
                tbottleneck="DDR" if t_c>t_v else "VRAM")

print("═"*90)
print("  Qwen4-35B-A3B @ 8GB-Pascal-box — 性能理论测算")
print("  GTX 1080 8GB (Pascal sm_61, GDDR5X 320 GB/s 理论) / i7-8700K 6C12T 4.2GHz AVX2")
print("  DDR4-2400 双通道 38.4 GB/s 理论 / PCIe Gen3 x16 15.75 GB/s 理论 / NVMe 2.4 GB/s")
print("═"*90)

print("\n【一】带宽：本机实测 vs 理论（4 个独立测量互相印证）")
print("─"*90)
for n,m,t,how in [("CPU 内存 流式读 (AVX2 6线程)",BW['ddr_stream'],BW['ddr_th'],"自研 membw，3 次"),
                  ("CPU 内存 有效 (推理)",      BW['ddr'],       BW['ddr_th'],"3B Q4_K_M 纯 CPU: 14.88 tok/s×1.922GB"),
                  ("GPU 显存 有效",            BW['vram'],      BW['vram_th'],"3B 全 GPU: 68.79 tok/s×1.922GB (0.5B→125.6 印证)"),
                  ("PCIe Gen3 x16 H2D",      BW['pcie'],      BW['pcie_th'],"256MiB pageable cudaMemcpy"),
                  ("NVMe 顺序读",              BW['nvme'],      3.5,          "dd iflag=direct")]:
    print(f"  {n:<32}{m:7.1f} GB/s   理论{t:7.2f}   达成{m/t*100:3.0f}%   {how}")
print(f"  {'CPU FP32 算力':<32}{806:7.0f} GFLOPS  (6核×4.2GHz×32 FLOP/clk)")

print("\n【二】每 token 必读字节 — 性能的分母（GGUF 头部逐张量精确解析）")
print("─"*90)
print(f"  {'项目':<34}{'Q4_K_XL':>16}{'IQ2_XXS':>16}")
for k,nm in [("routed","路由专家 40层×256 全量"),("act","  └ 激活 8/256（实际读）"),
             ("dense","非专家层 attn/ssm/hc/norm"),("shared","共享专家"),
             ("head","lm_head output"),("per_tok","★ 每 token 合计")]:
    mark = "★ " if k=="per_tok" else "  "
    print(f"  {mark}{nm:<32}{Q4[k]/MiB:9.1f} MiB   {IQ2[k]/MiB:9.1f} MiB")
print(f"  {'':<34}{Q4['per_tok']/1e9:9.2f} GB    {IQ2['per_tok']/1e9:9.2f} GB")
print(f"\n  ▸ 激活专家只占 {Q4['act']/Q4['per_tok']*100:.0f}%，非专家层占 {Q4['fixed']/Q4['per_tok']*100:.0f}% —— 后者无法稀疏化")
print(f"  ▸ 激活参数 ≈3.1B → 算术强度 {2*3.1e9/Q4['per_tok']:.2f} FLOP/byte（<10 即访存受限）")

print("\n【三】单一瓶颈的上限（Q4_K_XL）")
print("─"*90)
P=Q4['per_tok']
for n,bwv in [("VRAM 有效 132 GB/s",BW['vram']),("VRAM 理论 320 GB/s",BW['vram_th']),
              ("DDR 有效 28.6 GB/s",BW['ddr']),("DDR 理论 38.4 GB/s",BW['ddr_th']),
              ("PCIe 上传 7.7 GB/s",BW['pcie'])]:
    print(f"  {n:<32}{bwv*1e9/P:8.1f} tok/s")
print(f"  {'CPU 算力 806 GFLOPS×25%':<32}{806e9*0.25/(2*3.1e9):8.1f} tok/s")

print("\n【四】各放置方案：理论 vs 实测（本机）")
print("─"*90)
print(f"  {'显存内专家层':<12}{'CPU侧字节':>12}{'GPU侧字节':>12}{'理想ms':>8}{'理想tok/s':>10}{'实测tok/s':>10}{'并行效率':>9}{'瓶颈':>7}")
tests=[(0,21.8),(2,24.3),(4,29.5),(6,28.5),(8,27.5)]
rows=[]
for ngl,meas in tests:
    r=sched(Q4,ngl,BW['ddr'],BW['vram']); rows.append((ngl,r,meas))
    print(f"  {ngl:>8} 层{r['c']/MiB:11.0f}{r['v']/MiB:12.0f}{r['t']:8.1f}{r['tps']:10.1f}{meas:10.1f}{meas/r['tps']*100:8.0f}%{r['tbottleneck']:>7}")
eff = sum(m for _,r,m in rows)/sum(r['tps'] for _,r,m in rows)
print(f"\n  平均并行效率 = {eff*100:.0f}%（理想模型假设 CPU/GPU 完全异步，实际有同步屏障、PCIe 往返、")
print(f"  MoE 路由的 gather/scatter 开销，故实测约为理想的 {eff*100:.0f}%）")

print("\n【五】用标定系数修正后的跨机器预测")
print("─"*90)
print(f"  {'机器':<40}{'显存':>6}{'专家层':>7}{'DDR':>6}{'VRAM':>7}{'预测':>8}{'实测':>8}")
machines=[
 ("本机 GTX1080 8GB / DDR4-2400",   8, 4, 28.6, 132.2, 29.5),
 ("RTX 4060Ti 16GB / DDR5-6000",   16, 20, 45.0, 210.0, None),
 ("another box RTX5080 16GB / DDR5", 16, 20, 55.0, 550.0, 192.5),
 ("RTX 4090 24GB / DDR5-6400",     24, 32, 55.0, 780.0, None),
 ("RTX 5090 32GB / DDR5-6400",     32, 40, 55.0, 1400.0, None),
]
for nm,vmem,ngl,ddr,vbw,meas in machines:
    r=sched(Q4,min(ngl,40),ddr,vbw); pred=r['tps']*eff
    ms=f"{meas:8.0f}" if meas else "       —"
    print(f"  {nm:<40}{vmem:4d}GB{ngl:7d}{ddr:6.0f}{vbw:7.0f}{pred:8.0f}{ms}")
print(f"\n  → 本机预测 {sched(Q4,4,BW['ddr'],BW['vram'])['tps']*eff:.0f} vs 实测 29.5 ✓")
print(f"  → RTX5080 预测 {sched(Q4,20,55,550)['tps']*eff:.0f} vs another box 实测 165–220 ✓（同一量级，模型可信）")

print("\n【六】本机绝对天花板")
print("─"*90)
ceil_all_vram = BW['vram']*1e9/P
print(f"  ① 若 40 层专家全在 GPU（需 23 GB 显存）：纯 VRAM 带宽 → {ceil_all_vram:5.1f} tok/s")
print(f"     （当前 29.5 = 该天花板的 {29.5/ceil_all_vram*100:.0f}%，因为 8GB 只能放 4 层）")
print(f"  ② 若换 IQ2_XXS（每 token 只读 {IQ2['per_tok']/1e9:.2f} GB，少 {Q4['per_tok']/IQ2['per_tok']-1:.0%}）：")
for ngl in (4,12,23):
    r=sched(IQ2,ngl,BW['ddr'],BW['vram'])
    print(f"       {ngl:2d} 层专家上卡 → 理想 {r['tps']:5.1f}，标定后 {r['tps']*eff:5.1f} tok/s")
print(f"  ③ 若 CPU 从 6 核换成 16 核（DDR 带宽不变）：无效 —— DDR 是硬墙")
print(f"  ④ 若换双通道 DDR5-6400（~90 GB/s 有效）但保留 8GB 卡：")
r=sched(Q4,4,86,BW['vram']); print(f"       → 理想 {r['tps']:5.1f}，标定后 {r['tps']*eff:5.1f} tok/s  ← 瓶颈从 DDR 转到 VRAM")

print("\n【七】关键结论")
print("─"*90)
r=sched(Q4,4,BW['ddr'],BW['vram'])
print(f"  1. 当前配置 CPU 侧 {r['c']/MiB:.0f} MiB 需 {r['t_c']:.1f} ms，GPU 侧 {r['v']/MiB:.0f} MiB 需 {r['t_v']:.1f} ms")
print(f"     → 两侧**几乎完美平衡**（20.6 vs 17.5 ms），这是 n-cpu-moe=36 恰好最优的原因")
print(f"  2. 真正的墙是 **DDR4-2400 双通道 28.6 GB/s**：36 层专家×16.35 MiB = 588 MiB/token")
print(f"  3. 剩下 {(1-eff)*100:.0f}% 的效率损失来自 MoE 路由的 gather/scatter 与 CPU-GPU 同步，")
print(f"     属于 llama.cpp 实现开销，非硬件极限")
print(f"  4. 想突破 40 tok/s：必须减少每 token 字节（更小量化）或让更多专家进显存（更大显存）")
