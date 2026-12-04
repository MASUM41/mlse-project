#!/usr/bin/env bash
# Quick eager-mode smoke test (no CUDA graphs / no Triton compile).
set -uo pipefail
source "$HOME/venvs/mlse/bin/activate"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
LOG=/tmp/vllm_eager.log
vllm serve Qwen/Qwen2.5-0.5B \
  --gpu-memory-utilization 0.90 --max-model-len 2048 \
  --dtype bfloat16 --enforce-eager > "$LOG" 2>&1 &
VPID=$!
UP=0
for i in $(seq 1 100); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then echo "SERVER_UP after $((i*3))s"; UP=1; break; fi
  sleep 3
done
echo "=== KV lines ==="
grep -E "GPU KV cache size|Maximum concurrency" "$LOG" || echo "(none)"
echo "=== tail ==="
tail -6 "$LOG"
kill "$VPID" 2>/dev/null
[ "$UP" = "1" ] && echo "RESULT: eager mode WORKS" || echo "RESULT: eager mode FAILED"
