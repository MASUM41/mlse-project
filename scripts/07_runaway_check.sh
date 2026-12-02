#!/usr/bin/env bash
# 07 — Step 1 diagnosis: why do en->gu requests hit max_tokens? WSL2, ~15-20 min.
# Usage: bash scripts/07_runaway_check.sh [size=qwen2.5-7b] [quant=bf16]
#
# Runs at concurrency 1 (no batching effects), 50 measured requests each:
#   A. en->gu, cap 768   — the setting the grid used (reproduces the truncation)
#   B. en->gu, cap 2048  — enough room for every reference passage (max 1,931 tokens)
#   C. gu->en, cap 256   — control direction (0% truncation before)
# then classifies every request with src/analyze_runaway.py.
#
# How to read the result (results/tables/runaway_summary.csv):
#   cap_too_small high in A, and B mostly "stopped"   -> the cap was the problem; raise it
#   loop / overlong high in BOTH A and B              -> the model is the problem (finding)
source "$(dirname "$0")/common.sh"
SIZE="${1:-qwen2.5-7b}"
QUANT="${2:-bf16}"
MODEL="$(model_path "$SIZE" "$QUANT")"
TAG="runaway_${SIZE}_${QUANT}"
LOG="logs/vllm_${TAG}.log"
COMMON=(--model "$TAG" --tokenizer "$MODEL" --sweep 1 --warmup 3 --measured 50 --repeats 1)

require_headless
start_vllm "$MODEL" "$TAG" "$LOG"
wait_for_server 8000 "$VPID" "$LOG"

python src/serve_bench.py "${COMMON[@]}" --direction "en->gu" --tag "${TAG}_cap768"  --max-tokens 768
python src/serve_bench.py "${COMMON[@]}" --direction "en->gu" --tag "${TAG}_cap2048" --max-tokens 2048
python src/serve_bench.py "${COMMON[@]}" --direction "gu->en" --tag "${TAG}_cap256"  --max-tokens 256

python src/analyze_runaway.py --tokenizer "$MODEL" \
  --files results/raw/serving_${TAG}_cap*_requests.jsonl
echo
echo "Read results/tables/runaway_examples.md for the actual outputs."
