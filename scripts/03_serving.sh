#!/usr/bin/env bash
# 03 — serving benchmark for one (size, quant) cell (section 5). WSL2.
# Usage: bash scripts/03_serving.sh qwen2.5-7b bf16 [kv_cache_dtype: auto|fp8]
#
# Two natural-workload passes per direction (caps: en->gu 2048, gu->en 256; see serve_bench.py):
#   low   concurrency 1 8 32,  50 requests x 2 repeats   -> latency, H3, runaway rate
#   high  concurrency 64 128 256, 512 requests x 1       -> throughput, preemptions, the knee
#                                                           (needs more requests than slots)
# plus the length-matched control. Validates memory.py against vLLM's KV pool (default KV only).
# Skips itself if a current-format result already exists (FORCE=1 to redo).
source "$(dirname "$0")/common.sh"
export PYTHONUNBUFFERED=1
SIZE="${1:?usage: 03_serving.sh <size> <quant> [kv_dtype]}"
QUANT="${2:?quant}"
KV="${3:-auto}"
# tag = <size>_<quant>; the KV-cache ablation is <size>_bf16kvfp8 (decision_table splits at the last "_")
TAG="${SIZE}_${QUANT}"
if [ "$KV" != "auto" ]; then TAG="${TAG}kv${KV}"; fi
MODEL="$(model_path "$SIZE" "$QUANT")"
HF="$(hf_id "$SIZE")"
LOG="logs/vllm_${TAG}.log"
OUT="results/raw/serving_${TAG}_en_gu.csv"

if [ "${FORCE:-0}" != "1" ] && [ -f "$OUT" ] && head -1 "$OUT" | grep -q runaway_rate; then
  echo "[skip] $TAG (current-format result exists)"; exit 0
fi
if ! cell_fits "$SIZE" "$QUANT"; then
  echo "[no-fit] $SIZE $QUANT: weights do not fit the budget"; exit 0
fi
if [ "$QUANT" != "bf16" ] && [ ! -f "$MODEL/config.json" ]; then
  echo "[missing] $MODEL: quantize first"; exit 1
fi
require_headless || exit 2

start_vllm "$MODEL" "$TAG" "$LOG" --kv-cache-dtype "$KV"
wait_for_server 8000 "$VPID" "$LOG" || exit 1
grep -E "GPU KV cache size|Maximum concurrency" "$LOG" || true
if [ "$KV" = "auto" ]; then
  python src/memory.py --log "$LOG" --validate-model "$SIZE" --validate-quant "$QUANT" || true
fi

COMMON=(--model "$TAG" --tokenizer "$HF" --tag "$TAG")
for DIR in "en->gu" "gu->en"; do
  timeout 14400 python src/serve_bench.py "${COMMON[@]}" --direction "$DIR" \
    --sweep 1 8 32 --warmup 4 --measured 50 --repeats 2 || echo "[FAIL] $TAG $DIR low"
  timeout 14400 python src/serve_bench.py "${COMMON[@]}" --direction "$DIR" --name-suffix _high \
    --sweep 64 128 256 --warmup 16 --measured 512 --repeats 1 --no-save-texts || echo "[FAIL] $TAG $DIR high"
  timeout 3600 python src/serve_bench.py "${COMMON[@]}" --direction "$DIR" \
    --length-matched --matched-tokens 128 --matched-output 64 \
    --sweep 1 16 64 --warmup 3 --measured 30 --repeats 1 || echo "[FAIL] $TAG $DIR lm"
done
echo "done: $TAG (vLLM log $LOG)"
