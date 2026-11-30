#!/usr/bin/env bash
# 03 — serving benchmark for one (size, quant) cell (section 5). WSL2.
# Usage: bash scripts/03_serving.sh qwen2.5-7b bf16 [kv_cache_dtype: auto|fp8]
# Runs natural en->gu and gu->en sweeps (stop at the knee), the length-matched
# control in both directions, and validates memory.py against vLLM's KV pool.
source "$(dirname "$0")/common.sh"
SIZE="${1:?usage: 03_serving.sh <size> <quant> [kv_dtype]}"
QUANT="${2:?quant}"
KV="${3:-auto}"
TAG="${SIZE}_${QUANT}"
if [ "$KV" != "auto" ]; then TAG="${TAG}_kv${KV}"; fi
MODEL="$(model_path "$SIZE" "$QUANT")"
LOG="logs/vllm_${TAG}.log"

if ! cell_fits "$SIZE" "$QUANT"; then
  echo "$SIZE $QUANT: weights do not fit the budget (DOES_NOT_FIT in the memory table)"; exit 0
fi
if [ "$QUANT" != "bf16" ] && [ ! -f "$MODEL/config.json" ]; then
  echo "missing $MODEL; run scripts/04_quality_grid.sh (it quantizes) first"; exit 1
fi
require_headless

start_vllm "$MODEL" "$TAG" "$LOG" --kv-cache-dtype "$KV"
wait_for_server 8000 "$VPID" "$LOG"
grep -E "GPU KV cache size|Maximum concurrency" "$LOG" || true
python src/memory.py --log "$LOG" --validate-model "$SIZE" --validate-quant "$QUANT" || true

for DIR in "en->gu" "gu->en"; do
  python src/serve_bench.py --model "$TAG" --tokenizer "$MODEL" --direction "$DIR" --tag "$TAG" --stop-on-knee
  python src/serve_bench.py --model "$TAG" --tokenizer "$MODEL" --direction "$DIR" --tag "$TAG" \
    --length-matched --sweep 1 16 64 --repeats 1
done
echo "done: $TAG (vLLM log $LOG)"
