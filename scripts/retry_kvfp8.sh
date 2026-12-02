#!/usr/bin/env bash
# retry_kvfp8.sh — one attempt at the FP8 KV-cache ablation using the FLASH_ATTN
# backend (the default flashinfer-native path crashed vLLM engine init on sm_89).
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTHONUNBUFFERED=1

TAG="qwen2.5-7b_bf16kvfp8"
HF="Qwen/Qwen2.5-7B-Instruct"
LOG="logs/vllm_${TAG}.log"

echo "=== starting vLLM with FLASH_ATTN + fp8 KV ==="
vllm serve "$HF" --served-model-name "$TAG" \
  --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 256 \
  --no-enable-prefix-caching --seed 0 --kv-cache-dtype fp8 > "$LOG" 2>&1 &
VPID=$!

UP=0
for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && { UP=1; echo "SERVER UP after $((i*2))s"; break; }
  kill -0 "$VPID" 2>/dev/null || { echo "process died"; break; }
  sleep 2
done

if [ "$UP" = "1" ]; then
  grep -E "GPU KV cache size|kv_cache_dtype" "$LOG" | tail -2
  echo "=== running serving passes ==="
  for DIR in "en->gu" "gu->en"; do
    python src/serve_bench.py --model "$TAG" --tokenizer "$HF" --direction "$DIR" --tag "$TAG" \
      --sweep 1 8 32 --warmup 4 --measured 50 --repeats 2 --max-tokens 700 >> "logs/${TAG}.run.log" 2>&1 \
      && echo "  pass1 $DIR ok" || echo "  pass1 $DIR FAIL"
    python src/serve_bench.py --model "$TAG" --tokenizer "$HF" --direction "$DIR" --tag "$TAG" \
      --sweep 64 128 256 --warmup 3 --measured 200 --repeats 1 --max-tokens 700 --name-suffix high >> "logs/${TAG}.run.log" 2>&1 \
      && echo "  pass2 $DIR ok" || echo "  pass2 $DIR FAIL"
  done
  echo "RESULT: KVFP8 SUCCESS"
else
  echo "RESULT: KVFP8 FAILED"
  grep -iE "error|traceback|assert" "$LOG" | tail -5
fi
kill "$VPID" 2>/dev/null
