#!/usr/bin/env python3
"""Qwen4-35B-A3B 的逐层字节精确账本 + roofline 测算（读 GGUF 头部，不读权重）"""
import sys, re, collections, json

sys.path.insert(0, '$HOME')
from gguf_bytes import parse, GT_NAME

M1 = "$HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
M2 = "$HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"

def bucket(name):
    """decode 时该张量的读取语义"""
    n = name
    if "token_embd" in n: return "embed"          # decode 只取 1 行
    if "per_layer_token_embd" in n or "ple_" in n: return "engram"  # 只取 1 行
    if "nextn" in n: return "mtp"
    if "_exps" in n and "shexp" not in n: return "routed"   # 只读 top-8
    if "shexp" in n: return "shared"
    if re.search(r"blk\.\d+\.", n): return "dense_layer"    # attn/ssm/hc/norm，全读
    return "head"                                          # output / 最终 norm

def layer_of(name):
    m = re.match(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else -1

meta, t1 = parse(M1)
_, t2 = parse(M2)

tot = collections.defaultdict(float)
per_layer = collections.defaultdict(lambda: collections.defaultdict(float))
types = collections.Counter()
for name, dims, ty, off, nb in t1:
    b = bucket(name); L = layer_of(name)
    tot[b] += nb
    per_layer[L][b] += nb
    types[GT_NAME.get(ty, ty)] += nb
engram_bytes = sum(nb for *_ , nb in [(x[0],x[4]) for x in t2]) if False else sum(x[4] for x in t2)

print("="*78)
print("A. Q4_K_XL 张量账本（shard1，decode 语义分类）")
print("="*78)
T = sum(tot.values())
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {v/2**20:9.1f} MiB  {v/T*100:5.1f}%   {k}")
print(f"  {'-'*40}")
print(f"  {T/2**20:9.1f} MiB  100.0%   合计 shard1")
print(f"  {engram_bytes/2**20:9.1f} MiB          engram 表 (shard2, IQ4_NL)")

print()
print("="*78)
print("B. 逐层明细（每层 routed 专家总字节 / 每层非专家字节）")
print("="*78)
rows = []
for L in sorted(per_layer):
    d = per_layer[L]
    routed = d.get("routed", 0)
    dense = d.get("dense_layer", 0) + d.get("shared", 0)
    rows.append((L, routed, dense))
layer_rows = [r for r in rows if r[0] >= 0]
print(f"  层号   routed专家(全256)   dense(attn+ssm+hc)   8/256 专家读")
for L, routed, dense in layer_rows[:6]:
    print(f"  {L:4d}  {routed/2**20:14.1f} MiB  {dense/2**20:14.1f} MiB  {routed*8/256/2**20:12.1f} MiB")
print(f"  ... ({len(layer_rows)} 层)")
print(f"  合计  {sum(r[1] for r in layer_rows)/2**20:14.1f} MiB  {sum(r[2] for r in layer_rows)/2**20:14.1f} MiB  "
      f"{sum(r[1]*8/256 for r in layer_rows)/2**20:12.1f} MiB")
head = tot.get("head", 0)
print(f"  head/output: {head/2**20:.1f} MiB")

# per-token decode 读取量
routed_all = sum(r[1] for r in layer_rows)
dense_all  = sum(r[2] for r in layer_rows)
per_tok_experts = routed_all * 8 / 256
per_tok = per_tok_experts + dense_all + head
print()
print("="*78)
print("C. 每 token 必须从内存读的字节（decode）")
print("="*78)
print(f"  路由专家 (8/256 × {routed_all/2**20:.0f} MiB) : {per_tok_experts/2**20:8.1f} MiB")
print(f"  非专家层 (attn+ssm+hc+shared+norm)     : {dense_all/2**20:8.1f} MiB")
print(f"  head/output                            : {head/2**20:8.1f} MiB")
print(f"  ────────────────────────────────────────────────────")
print(f"  合计                                    : {per_tok/2**20:8.1f} MiB = {per_tok/1e9:.3f} GB / token")

json.dump({"per_tok": per_tok, "per_tok_experts": per_tok_experts, "dense": dense_all,
           "head": head, "routed_all": routed_all, "engram": engram_bytes,
           "tot": T, "types": dict(types)}, open("/tmp/ledger.json","w"), indent=1)
print("\n(账本已存 /tmp/ledger.json)")
