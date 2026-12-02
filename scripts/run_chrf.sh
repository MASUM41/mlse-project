#!/usr/bin/env bash
# Run chrF (FLORES) for every quality cell; build missing quantized checkpoints
# on demand; merge chrF into the existing per-cell JSONs.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
CALIB="${CALIB:-data/processed/calib_mix.jsonl}"

for SIZE in qwen2.5-1.5b qwen2.5-3b qwen2.5-7b; do
  HF="$(hf_id "$SIZE")"
  for Q in bf16 fp8 int8 int4; do
    OUT="quality_${SIZE}_${Q}"
    MODEL="$HF"
    if [ "$Q" != "bf16" ]; then
      MODEL="models/${SIZE}-${Q}"
      if [ ! -f "$MODEL/config.json" ]; then
        echo "=== quantize $SIZE -> $Q ==="
        EXTRA=(); [ "$Q" = "int4" ] && EXTRA=(--calib "$CALIB")
        python src/quantize.py --model "$HF" --quant "$Q" --out "$MODEL" "${EXTRA[@]}" \
          >> "logs/quantize_${SIZE}_${Q}.log" 2>&1 || { echo "  quant FAIL"; continue; }
      fi
    fi
    echo "=== chrF $SIZE [$Q] ==="
    python src/quality.py --model "$MODEL" --tokenizer "$HF" --quant "$Q" --size "$SIZE" \
      --metrics chrf --backend vllm --out "$OUT" --merge >> "logs/chrf_${SIZE}_${Q}.log" 2>&1 \
      && echo "  ok" || echo "  FAIL (logs/chrf_${SIZE}_${Q}.log)"
  done
done
echo "CHRF DONE"
