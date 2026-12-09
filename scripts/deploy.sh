#!/usr/bin/env bash
# 切换到本会话调优出的最优配置（可反复执行）
#
# 用法：
#   bash 80-deploy-best.sh              # 用默认最优（Q3_K_XL + ncmoe36 + cache1536 + share0.95）
#   QUANT=q4 bash deploy.sh     # 改用 Q4_K_XL（质量略高、速度略低）
#   QUANT=iq2 bash deploy.sh    # 改用 IQ2_XXS（最快、质量待评估）
#   PORT=8081 bash deploy.sh
#
# 会做的事：
#   1. 备份已有的 llama-qwen4.service
#   2. 停掉可能的旧实例（只停本 unit）
#   3. 写入新 unit 并启动
#   4. 验证 /health 与一次真实请求
set -uo pipefail
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
QUANT="${QUANT:-iq2}"
PORT="${PORT:-8081}"
CTX="${CTX:-16384}"
NCPUMOE="${NCPUMOE:-32}"
CACHE="${CACHE:-1536}"
SHARE="${SHARE:-0.95}"
NP="${NP:-1}"          # 单用户只留 1 个 slot，省 KV 显存（实测 +2%）
BIN="$HOME/llama-cuda/llama-b13068/llama-server"
CUDART="$HOME/llama-cuda/cudart-llama-b13068-bin-ubuntu-cuda-12.8-x64"
M2="$HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT_NAME="${UNIT_NAME:-llama-qwen4}"
UNIT="$UNIT_DIR/$UNIT_NAME.service"

case "$QUANT" in
  q4)  M1="$HOME/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"; QN="Q4_K_XL" ;;
  q3)  M1="$HOME/models/gguf/Q3-shard1.gguf";  QN="Q3_K_XL" ;;
  iq2) M1="$HOME/models/gguf/IQ2-shard1.gguf"; QN="IQ2_XXS" ;;
  *) echo "未知 QUANT=$QUANT（可选 q4/q3/iq2）"; exit 1 ;;
esac

[ -x "$BIN" ] || { echo "找不到 $BIN"; exit 1; }
[ -s "$M1" ] || { echo "找不到模型 $M1"; exit 1; }
mkdir -p "$UNIT_DIR"

# 备份旧 unit（如果内容不是本脚本生成的）
if [ -f "$UNIT" ] && ! grep -q "n-cpu-moe $NCPUMOE" "$UNIT" 2>/dev/null; then
  cp "$UNIT" "$UNIT.bak.$(date +%Y%m%d-%H%M%S)" && echo "已备份旧 unit"
fi

cat > "$UNIT" <<EOF
[Unit]
Description=Qwen4-35B-A3B (llama.cpp + CUDA, 8GB-Pascal-box 调优配置)
After=default.target

[Service]
Type=simple
WorkingDirectory=$HOME
Environment=LD_LIBRARY_PATH=$CUDART
# 只清理本服务自己的残留进程（用端口精确匹配，避免误杀其它会话的实例）
ExecStartPre=-/usr/bin/pkill -9 -f "llama-server.*--port $PORT"
ExecStartPre=-/bin/sleep 2
ExecStart=$BIN \\
  -m $M1 --shard $M2 \\
  --alias qwen4-35b --host 0.0.0.0 --port $PORT --api-key local-key \\
  -ngl 99 --n-cpu-moe $NCPUMOE \\
  -c $CTX -t 6 -tb 12 -b 2048 -ub 1024 -np $NP \\
  --moe-cache-mib $CACHE --moe-cache-cpu-share $SHARE \\
  --lazy-mode on --fit off
Restart=on-failure
RestartSec=10
TimeoutStartSec=1800
KillSignal=SIGINT

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable "$UNIT_NAME.service" >/dev/null 2>&1
systemctl --user restart "$UNIT_NAME.service"
echo "等待模型加载（最多 5 分钟）…"
for i in $(seq 1 100); do
  sleep 3
  curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && break
done

echo "--- 状态 ---"
systemctl --user is-active "$UNIT_NAME.service"
systemctl --user show -p NRestarts --value "$UNIT_NAME.service"
nvidia-smi --query-gpu=memory.used --format=csv,noheader

echo "--- 冒烟测试 ---"
curl -s -m 300 -H "Authorization: Bearer local-key" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"用一句话说明 MoE 的核心思想。"}],"max_tokens":200}' \
  "http://127.0.0.1:$PORT/v1/chat/completions" | python3 -c "
import sys,json
d=json.load(sys.stdin); t=d['timings']
print('decode=%.1f tok/s  prefill=%.0f tok/s'%(t['predicted_per_second'],t['prompt_per_second']))
print('reply:', (d['choices'][0]['message'].get('content') or '')[:80])
"
echo "部署完成：$QN / port $PORT / ncmoe $NCPUMOE / cache ${CACHE}MiB / share $SHARE"