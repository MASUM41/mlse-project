#!/usr/bin/env bash
# Test vLLM actually starts now that a compiler is available (no sudo).
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"
cd "$ROOT"
source scripts/common.sh
echo "CC=$CC"
echo "gcc resolves: $(command -v gcc)"
echo "ninja resolves: $(command -v ninja)"

LOG=/tmp/vllm_start_test.log
python -c "import vllm; print('vllm', vllm.__version__)" 2>&1 | tail -1

echo "=== starting vllm serve (180s budget) ==="
timeout 300 vllm serve Qwen/Qwen2.5-0.5B \
  --gpu-memory-utilization 0.90 --max-model-len 2048 --dtype bfloat16 \
  > "$LOG" 2>&1 &
VPID=$!
UP=0
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then echo "SERVER_UP after $((i*2))s"; UP=1; break; fi
  kill -0 "$VPID" 2>/dev/null || { echo "vLLM process died"; break; }
  sleep 2
done
echo "=== KV lines ==="
grep -E "GPU KV cache size|Maximum concurrency" "$LOG" || echo "(none)"
echo "=== errors ==="
grep -iE "error|traceback|_find_compiler|assert" "$LOG" | tail -5 || echo "(none)"
kill "$VPID" 2>/dev/null
[ "$UP" = "1" ] && echo "RESULT: vLLM STARTS" || echo "RESULT: vLLM FAILED (see $LOG)"
