#!/usr/bin/env bash
# 03 — launch vLLM server (WSL2) + run serving sweep (section 5).
# Usage: bash scripts/03_serving.sh <hf_id_or_path> <tag>
set -euo pipefail
MODEL="${1:?usage: 03_serving.sh <model> <tag>}"
TAG="${2:-run}"

export CUDA_VISIBLE_DEVICES=0
mkdir -p logs

echo "launching vLLM for $MODEL ..."
vllm serve "$MODEL" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --max-num-seqs 256 \
  --dtype bfloat16 \
  --no-enable-prefix-caching \
  > "logs/vllm_${TAG}.log" 2>&1 &
VPID=$!
echo "vllm pid=$VPID; waiting for server..."

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "server up after ${i}s"; break
  fi
  sleep 1
done

echo "=== vLLM KV cache lines (sanity 10.3) ==="
grep -E "GPU KV cache size|Maximum concurrency" "logs/vllm_${TAG}.log" || true

for DIR in "en->gu" "gu->en"; do
  python src/serve_bench.py --model "$MODEL" --direction "$DIR" --tag "$TAG"
done

kill $VPID 2>/dev/null || true
echo "done; logs in logs/vllm_${TAG}.log"
