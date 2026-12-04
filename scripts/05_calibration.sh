#!/usr/bin/env bash
# 05 — calibration-language ablation for H5 (section 8). WSL2.
# Equal-token calibration sets -> INT4 GPTQ -> quality, for one model size.
# Usage: bash scripts/05_calibration.sh [qwen2.5-7b]
source "$(dirname "$0")/common.sh"
SIZE="${1:-qwen2.5-7b}"
HF="$(hf_id "$SIZE")"

# (Re)build calibration sets only if missing or REBUILD_CALIB=1.
# Default: use the existing equal-token sets (avoids a Wikipedia download).
if [ "${REBUILD_CALIB:-0}" = "1" ] || [ ! -f data/processed/calib_en.jsonl ] || [ ! -f data/processed/calib_gu.jsonl ] || [ ! -f data/processed/calib_mix.jsonl ]; then
  echo "building calibration sets (source=${CALIB_SOURCE:-opus100})..."
  python src/build_calibration.py --source "${CALIB_SOURCE:-opus100}" --tokenizer "$HF" || exit 1
else
  echo "using existing calibration sets: $(wc -l < data/processed/calib_en.jsonl) en / $(wc -l < data/processed/calib_gu.jsonl) gu / $(wc -l < data/processed/calib_mix.jsonl) mix"
fi

for SET in calib_en calib_gu calib_mix; do
  OUT="quality_ablation_${SIZE}_${SET}"
  if [ -f "results/raw/${OUT}.json" ]; then echo "[skip] $OUT"; continue; fi
  M="models/${SIZE}-int4-${SET}"
  echo "=== $SET ==="
  python src/quantize.py --model "$HF" --quant int4 --calib "data/processed/${SET}.jsonl" --out "$M" --seed 0 \
    >> "logs/quantize_${SIZE}_${SET}.log" 2>&1 || { echo "FAILED quantize $SET"; continue; }
  python src/quality.py --model "$M" --tokenizer "$HF" --quant int4 --size "$SIZE" --calib "$SET" \
    --backend vllm --out "$OUT" >> "logs/${OUT}.log" 2>&1 || echo "FAILED: $OUT"
done
python src/verdicts.py
