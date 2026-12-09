#!/usr/bin/env python3
"""从 GGUF 头部精确统计各类张量的字节数（不读权重数据，只读元数据）。"""
import struct, sys, collections

# ggml type -> (block_size, type_size)
GT = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),
      10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),
      16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),
      22:(256,82),23:(256,136),24:(256,56),25:(1,2),26:(1,4),27:(32,17),28:(32,18),
      29:(256,84),30:(1,2),34:(256,54),35:(256,66),36:(256,74),37:(256,98),
      38:(256,110),39:(256,50)}
GT_NAME = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
           10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",
           16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",
           22:"IQ2_S",23:"IQ4_XS",24:"IQ1_M",25:"BF16",26:"F32",27:"Q4_0_4_4",
           28:"Q4_0_4_8",29:"Q4_0_8_8",30:"BF16",34:"IQ1_M",35:"IQ2_XXS",36:"IQ2_XS",
           37:"IQ3_XXS",38:"IQ3_S",39:"IQ1_S"}
# metadata value types
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def skip_val(f, t):
    if t in SZ:
        f.read(SZ[t])
    elif t == 8:
        read_str(f)
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            skip_val(f, et)
    else:
        raise ValueError(f"unknown kv type {t}")

def parse(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", "not gguf"
    ver = struct.unpack("<I", f.read(4))[0]
    n_tensor = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]
    meta = {}
    for _ in range(n_kv):
        k = read_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        if t == 8:
            meta[k] = read_str(f)
        else:
            skip_val(f, t)
    tensors = []
    for _ in range(n_tensor):
        name = read_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        n_elem = 1
        for d in dims: n_elem *= d
        bs, ts = GT.get(ty, (1, 0))
        nbytes = (n_elem // bs) * ts if bs else 0
        tensors.append((name, dims, ty, off, nbytes))
    f.close()
    return meta, tensors

def classify(name):
    n = name
    if "per_layer_token_embd" in n or "ple_" in n: return "engram (PLE n-gram 表)"
    if "nextn" in n: return "MTP draft 层"
    if "_exps" in n and "shexp" not in n: return "routed experts (路由专家 256)"
    if "shexp" in n: return "shared expert (共享专家)"
    if "token_embd" in n or ".output" in n: return "embedding / lm_head"
    if "ssm_" in n or "delta" in n: return "Gated DeltaNet (30 层)"
    if "attn_" in n or "qsa" in n or "indexer" in n: return "Qwen Sparse Attention (10 层)"
    if "hc_" in n: return "hyper-connection"
    if "norm" in n: return "norm"
    if "ffn_" in n: return "ffn 其他"
    return "其他"

if __name__ == "__main__":
    for path in sys.argv[1:]:
        meta, tensors = parse(path)
        agg = collections.defaultdict(lambda: [0,0])
        for name, dims, ty, off, nb in tensors:
            k = classify(name)
            agg[k][0] += nb
            agg[k][1] += 1
        total = sum(v[0] for v in agg.values())
        print(f"\n=== {path.split('/')[-1]} ===")
        print(f"  张量数={len(tensors)}  数据总字节={total:,} ({total/2**30:.2f} GiB)")
        for k, (nb, c) in sorted(agg.items(), key=lambda x:-x[1][0]):
            print(f"  {nb/2**20:9.1f} MiB  {nb/total*100:5.1f}%  n={c:4d}  {k}")
        # 量化类型分布
        q = collections.Counter()
        for name, dims, ty, off, nb in tensors:
            q[GT_NAME.get(ty, f"type{ty}")] += nb
        print("  量化类型:", ", ".join(f"{k}={v/2**20:.0f}MiB" for k,v in q.most_common(8)))
