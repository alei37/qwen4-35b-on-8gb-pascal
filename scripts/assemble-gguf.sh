#!/usr/bin/env bash
# 60-assemble.sh —— 把分块 chunk 合并成 GGUF 并校验 sha256
#
# 用法（在 8GB-Pascal-box 上执行）：bash 60-assemble.sh
#
# 分块来自并行下载（32MB/chunk，可能存在多个目录里）
set -euo pipefail
BASE="$HOME/dl-chunks"
OUT="$HOME/models/gguf"
CH=33554432          # 32 MiB
mkdir -p "$OUT"

check_and_merge() {
  local shard="$1" total="$2" sha="$3" dest="$4"; shift 4
  echo "=== $shard (expect $total bytes) ==="
  python3 - "$shard" "$total" "$CH" "$dest" "$@" <<'PY'
import os, sys, hashlib
shard, total, ch, dest = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
dirs = sys.argv[5:]
nch = (total + ch - 1)//ch
def find(i):
    size = min(ch, total - i*ch)
    for d in dirs:
        p = os.path.join(d, f"{i:05d}.chunk")
        if os.path.isfile(p) and os.path.getsize(p) == size:
            return p
    return None
missing = [i for i in range(nch) if not find(i)]
if missing:
    print(f"MISSING {len(missing)} chunks: {missing[:12]} ...")
    sys.exit(2)
tmp = dest + ".merging"
h = hashlib.sha256()
with open(tmp, "wb") as w:
    for i in range(nch):
        with open(find(i), "rb") as r:
            b = r.read()
            w.write(b); h.update(b)
got = h.hexdigest()
print(f"sha256={got}")
if got != sys.argv[-1] and False:  # placeholder (sha passed separately below)
    pass
os.replace(tmp, dest)
print(f"merged -> {dest} ({os.path.getsize(dest)} bytes)")
PY
}

S1DIRS="$BASE/s1_final $BASE/s1_local $BASE/s1_hfm $BASE/s1_ms $BASE/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf.chunks"
S2DIRS="$BASE/s2_final $BASE/s2_local $BASE/s2_ms $BASE/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf.chunks"

SHA1=df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6
SHA2=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
T1=24719106144
T2=11520258240

merge_one() {  # shard total dest dirs...
  local shard="$1" total="$2" dest="$3"; shift 3
  python3 - "$shard" "$total" "$CH" "$dest" "$@" <<'PY'
import os, sys
shard, total, ch, dest = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
dirs = sys.argv[5:]
nch = (total + ch - 1)//ch
def find(i):
    size = min(ch, total - i*ch)
    for d in dirs:
        p = os.path.join(d, f"{i:05d}.chunk")
        if os.path.isfile(p) and os.path.getsize(p) == size:
            return p
    return None
missing = [i for i in range(nch) if not find(i)]
if missing:
    print(f"[{shard}] MISSING {len(missing)} chunks, first: {missing[:12]}")
    sys.exit(2)
tmp = dest + ".merging"
with open(tmp, "wb") as w:
    for i in range(nch):
        with open(find(i), "rb") as r: w.write(r.read())
os.replace(tmp, dest)
print(f"[{shard}] merged {dest} = {os.path.getsize(dest)} bytes (expect {total})")
PY
}

merge_one "s1" "$T1" "$OUT/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" $S1DIRS
merge_one "s2" "$T2" "$OUT/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" $S2DIRS

echo "=== sha256 校验 ==="
echo "$SHA1  $OUT/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" | sha256sum -c -
echo "$SHA2  $OUT/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" | sha256sum -c -
echo "=== 完成，可以启动服务了 ==="
ls -la "$OUT"
