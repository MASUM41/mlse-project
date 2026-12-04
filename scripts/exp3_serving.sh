#!/usr/bin/env bash
# Exp 3 driver v3 — direction-appropriate max_tokens so Gujarati output (≈4x
# more tokens than English) is NOT truncated. Natural + length-matched control.
source "$(dirname "$0")/common.sh"
export PYTHONUNBUFFERED=1
LOG=logs/exp3_serving.log
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

SWEEP="1 8 32 64 128"
MEASURED=50
REPEATS=2

say "=== EXP3 SERVING START v3 ==="
say "sweep='$SWEEP' measured=$MEASURED repeats=$REPEATS | dir-appropriate caps"

for SIZE in qwen2.5-1.5b qwen2.5-3b qwen2.5-7b; do
  HF="$(hf_id "$SIZE")"
  TAG="${SIZE}_bf16"
  if [ -f "results/raw/serving_${TAG}_en_gu.csv" ]; then say "[skip] $TAG"; continue; fi
  if ! cell_fits "$SIZE" bf16; then say "[no-fit] $SIZE"; continue; fi
  say "########## $TAG ##########"
  VLOG="logs/vllm_${TAG}.log"
  require_headless
  start_vllm "$HF" "$TAG" "$VLOG" --kv-cache-dtype auto
  if wait_for_server 8000 "$VPID" "$VLOG"; then
    grep -E "GPU KV cache size" "$VLOG" | tee -a "$LOG" || true
    for DIR in "en->gu" "gu->en"; do
      # Gujarati references reach ~1,900 Qwen tokens: en->gu needs 2048 (700 cut off valid
      # translations). What still hits the cap is a runaway, reported as runaway_rate.
      if [ "$DIR" = "en->gu" ]; then CAP=2048; else CAP=256; fi
      timeout 1500 python src/serve_bench.py --model "$TAG" --tokenizer "$HF" \
        --direction "$DIR" --tag "$TAG" --sweep $SWEEP --warmup 4 --measured $MEASURED --repeats $REPEATS \
        --max-tokens $CAP >> "$LOG" 2>&1 || say "[FAIL] $TAG $DIR natural"
      timeout 1500 python src/serve_bench.py --model "$TAG" --tokenizer "$HF" \
        --direction "$DIR" --tag "$TAG" --length-matched --matched-tokens 128 --matched-output 64 \
        --sweep 1 16 64 --warmup 3 --measured 30 --repeats 1 >> "$LOG" 2>&1 || say "[FAIL] $TAG $DIR lm"
    done
  else
    say "[FAIL] vLLM did not start for $TAG"
  fi
  kill "$VPID" 2>/dev/null; sleep 5
  say "[done] $TAG"
done
say "=== EXP3 SERVING END ==="
ls -1 results/raw/serving_qwen*.csv 2>/dev/null | tee -a "$LOG"
