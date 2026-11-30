#!/usr/bin/env bash
# vLLM smoke test: start a tiny model, wait for readiness, parse KV cache, stop.
# Run inside WSL:  bash scripts/wsl_smoke.sh
set -uo pipefail

source "$HOME/venvs/mlse/bin/activate"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export CUDA_VISIBLE_DEVICES=0

MODEL="${1:-Qwen/Qwen2.5-0.5B}"
PORT=8000
LOG=/tmp/vllm_smoke.log

echo "=== starting vllm serve $MODEL ==="
vllm serve "$MODEL" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 2048 \
  --dtype bfloat16 \
  > "$LOG" 2>&1 &
VPID=$!

echo "waiting for server..."
UP=0
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "SERVER UP after $((i*2))s"
    UP=1
    break
  fi
  sleep 2
done

if [ "$UP" != "1" ]; then
  echo "SERVER FAILED TO START — last 20 log lines:"
  tail -20 "$LOG"
  kill "$VPID" 2>/dev/null
  exit 1
fi

echo "=== KV cache / concurrency lines (sanity 10.3) ==="
grep -E "GPU KV cache size|Maximum concurrency" "$LOG" || echo "(no KV line found)"

echo "=== quick generation test ==="
curl -sf "http://127.0.0.1:${PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"Translate to Gujarati: Hello, how are you?\",\"max_tokens\":32,\"temperature\":0}" \
  | head -c 400
echo

echo "=== errors in log (if any) ==="
grep -iE "error|traceback|exception" "$LOG" | head -5 || echo "(none)"

kill "$VPID" 2>/dev/null
wait "$VPID" 2>/dev/null
echo "=== smoke test done ==="
