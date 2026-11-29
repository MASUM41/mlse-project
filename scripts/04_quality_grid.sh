#!/usr/bin/env bash
# 04 — quality grid (section 6). Drives quality.py over model x quant x lang x metric.
# This is the long-running job (hours). Regenerates results/raw/quality_*.json.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs results/raw

# Edit MODELS/QUANTS to match checkpoints produced by quantize.py
MODELS=(
  "Qwen/Qwen2.5-1.5B"
  "Qwen/Qwen2.5-3B"
  "Qwen/Qwen2.5-7B"
  "Qwen/Qwen2.5-14B"
)
QUANTS=("bf16" "fp8" "int8" "int4")

for M in "${MODELS[@]}"; do
  for Q in "${QUANTS[@]}"; do
    SLUG="$(basename "$M")_${Q}"
    echo "=== $M [$Q] ==="
    python -m src.quality --model "$M" --quant "$Q" \
      --metrics bpb chrf belebele \
      --out "quality_${SLUG}" \
      >> "logs/quality_${SLUG}.log" 2>&1 || echo "FAILED: $SLUG (see logs/)"
  done
done
echo "grid done; raw results in results/raw/"
