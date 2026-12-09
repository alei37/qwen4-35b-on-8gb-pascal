#!/usr/bin/env bash
# 30-bench.sh —— 在 8GB-Pascal-box 上用 llama-server 扫 Qwen4-35B-A3B 的启动参数组合
#
# 为什么不用 llama-bench：llama-bench 不支持 --shard / --moe-cache-mib / --moe-cache-cpu-share，
# 而 Qwen4 的 engram 表必须用 --shard 传入 → 只能用 llama-server + curl 测真实请求。
#
# 用法（在 8GB-Pascal-box 上执行）：
#   bash 30-bench.sh                  # 全部组合
#   BACKEND=cuda bash 30-bench.sh
#   ONLY=ncmoe40,mc4096 bash 30-bench.sh   # 只跑指定组合
#
# 输出：~/bench-xps8930/results.tsv（每行一次运行）与 bench.log
set -uo pipefail
export no_proxy="*" NO_PROXY="*"
HOME_DIR="${HOME}"
TAG=b13068
MODEL_DIR="${MODEL_DIR:-$HOME_DIR/models/gguf}"
M1="$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
M2="$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
MTP="$HOME_DIR/models/mtp/mtp-Qwen4-35B-A3B-Q4_K.gguf"
BACKEND="${BACKEND:-cuda}"
PORT="${PORT:-8099}"
OUT="${OUT:-$HOME_DIR/bench-xps8930}"
RES="$OUT/results.tsv"
LOG="$OUT/bench.log"
mkdir -p "$OUT"

if [ "$BACKEND" = cuda ]; then
  BIN="$HOME_DIR/llama-cuda/llama-$TAG"
  CUDART_DIR="$(dirname "$(find "$HOME_DIR/llama-cuda" -name 'libcudart.so*' 2>/dev/null | head -1)")"
  export LD_LIBRARY_PATH="${CUDART_DIR:-$HOME_DIR/llama-cuda}:${LD_LIBRARY_PATH:-}"
else
  BIN="$HOME_DIR/llama-vk/llama-$TAG"
fi
SERVER="$BIN/llama-server"
[ -x "$SERVER" ] || { echo "找不到 $SERVER"; exit 1; }
[ -s "$M1" ] || { echo "缺少模型分片 1: $M1"; exit 1; }
[ -s "$M2" ] || { echo "缺少模型分片 2(engram): $M2"; exit 1; }

[ -s "$RES" ] || printf "tag\tdec\tdraft_acc\tprefill\tprefill_n\trss_gib\tslots\tstatus\n" > "$RES"

PROMPT_DECODE='用中文写一段 400 字左右的短文，介绍混合精度在推理引擎里的作用，不要列点。'

wait_port() {
  local i
  for i in $(seq 1 200); do
    sleep 3
    curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && return 0
    pgrep -f "llama-server.*$PORT" >/dev/null || return 1
  done
  return 1
}

stop_server() {
  pkill -INT -f "llama-server.*--port $PORT" 2>/dev/null
  for i in $(seq 1 30); do
    pgrep -f "llama-server.*--port $PORT" >/dev/null || return 0
    sleep 1
  done
  pkill -KILL -f "llama-server.*--port $PORT" 2>/dev/null
}

# measure <tag> <max_tokens> -> 打印 "dec<TAB>prefill<TSV>n"
measure() {
  local tag="$1" nmax="${2:-256}"
  local body
  body=$(python3 - "$PROMPT_DECODE" "$nmax" <<'PY'
import json,sys
print(json.dumps({"model":"qwen4","messages":[{"role":"user","content":sys.argv[1]}],
                  "max_tokens":int(sys.argv[2]),"temperature":0.7,"top_p":0.95,"top_k":20}))
PY
)
  curl -s -m 900 -H "Content-Type: application/json" -d "$body" \
    "http://127.0.0.1:$PORT/v1/chat/completions" -o "$OUT/raw-$tag.json"
  python3 - "$OUT/raw-$tag.json" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    t=d["timings"]
    print(f'{t["predicted_per_second"]:.1f}\t{t["prompt_per_second"]:.0f}\t{t["prompt_n"]}')
except Exception as e:
    print(f'0\t0\t0')
PY
}

run() {
  local tag="$1"; shift
  if [ -n "${ONLY:-}" ] && ! echo ",$ONLY," | grep -q ",$tag,"; then return 0; fi
  echo "### [$tag] $*" | tee -a "$LOG"
  stop_server
  sleep 2
  # shellcheck disable=SC2086
  setsid nohup "$SERVER" -m "$M1" --shard "$M2" --host 127.0.0.1 --port "$PORT" \
      -b 2048 -ub 1024 -t 6 -tb 12 --no-webui "$@" > "$OUT/srv-$tag.log" 2>&1 &
  if ! wait_port; then
    echo -e "$tag\tFAIL\t-\t-\t-\t-\t-\tload_failed" | tee -a "$RES"
    tail -12 "$OUT/srv-$tag.log" | tee -a "$LOG"
    return 1
  fi
  # 摘要启动信息
  grep -aE "n_ctx|n_cpu_moe|MoE|moe cache|offloaded|KV self size|model size" "$OUT/srv-$tag.log" | tail -8 | tee -a "$LOG"
  local out dec pre pn rss
  out=$(measure "$tag" 256)
  dec=$(echo "$out" | cut -f1); pre=$(echo "$out" | cut -f2); pn=$(echo "$out" | cut -f3)
  sleep 2
  rss=$(ps -o rss= -C llama-server 2>/dev/null | awk '{s+=$1} END {printf "%.1f", s/1048576}')
  local acc
  acc=$(grep -a "n_draft" "$OUT/srv-$tag.log" | tail -1 | grep -oE "n_draft *= *[0-9]+ */ *[0-9]+" | head -1)
  echo -e "$tag\t$dec\t${acc:- -}\t$pre\t$pn\t${rss:- -}\t-\tOK" | tee -a "$RES"
}

# ───────── 组合 ─────────
# 1. 仅注意力在 GPU，全部专家在 CPU（最稳的起点）
run ncmoe40      -ngl 99 --n-cpu-moe 40
# 2. 专家层数递减（能多放几层进 8GB 显存）
for n in 34 30 26 22 18; do run "ncmoe$n" -ngl 99 --n-cpu-moe $n; done
# 3. MoE 缓存：最热专家进显存
run mc1536       -ngl 99 --n-cpu-moe 40 --moe-cache-mib 1536
run mc2560       -ngl 99 --n-cpu-moe 40 --moe-cache-mib 2560
run mc2560-s05   -ngl 99 --n-cpu-moe 40 --moe-cache-mib 2560 --moe-cache-cpu-share 0.5
run mc2560-s09   -ngl 99 --n-cpu-moe 40 --moe-cache-mib 2560 --moe-cache-cpu-share 0.95
# 4. engram 留盘 vs 常驻
run ncmoe40-lazy -ngl 99 --n-cpu-moe 40 --lazy-mode on
run ncmoe40-keep -ngl 99 --n-cpu-moe 40 --lazy-mode off
# 5. KV 量化 + flash attention
run ncmoe40-q8   -ngl 99 --n-cpu-moe 40 -ctk q8_0 -ctv q8_0
run ncmoe40-fa   -ngl 99 --n-cpu-moe 40 -fa on
# 6. 线程数
run ncmoe40-t12  -ngl 99 --n-cpu-moe 40 -t 12 -tb 12
# 7. MTP 投机解码（draft 头也留 CPU）
if [ -s "$MTP" ]; then
  run mtp        -ngl 99 --n-cpu-moe 40 --spec-type draft-mtp --spec-draft-model "$MTP" --spec-draft-n-cpu-moe 40
fi

stop_server
echo "== 完成。结果：$RES   详细日志：$LOG" | tee -a "$LOG"
column -t -s $'\t' "$RES" 2>/dev/null | tee -a "$LOG" || cat "$RES"
