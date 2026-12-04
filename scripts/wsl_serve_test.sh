#!/usr/bin/env bash
# Quick serving smoke: start vLLM on 1.5B (from cache), hit it once, stop.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=logs/vllm_test.log
start_vllm "Qwen/Qwen2.5-1.5B-Instruct" test "$LOG" --kv-cache-dtype auto
if wait_for_server 8000 "$VPID" "$LOG"; then
  echo "SERVER OK"
  grep -E "GPU KV cache size|Maximum concurrency" "$LOG" || true
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && echo "API OK"
else
  echo "SERVER FAILED"; tail -20 "$LOG"
fi
kill "$VPID" 2>/dev/null
