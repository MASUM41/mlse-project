#!/usr/bin/env bash
# 05 — calibration ablation (section 8): equal TOKEN budget en vs gu vs mix.
# Requires calibration files built with a matched token count (not sentence count).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
MODEL="Qwen/Qwen2.5-7B"

for SET in calib_en calib_gu calib_mix; do
  echo "=== $SET ==="
  python src/quantize.py --model "$MODEL" --method int4_w4a16_group128 \
    --calib "data/processed/${SET}.jsonl" \
    --out "models/qwen2.5-7b-int4-${SET}" \
    --seed 0
  python -m src.quality --model "models/qwen2.5-7b-int4-${SET}" --quant int4 \
    --metrics bpb chrf belebele --out "quality_ablation_${SET}"
done
echo "ablation done"
