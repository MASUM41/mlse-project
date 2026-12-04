#!/usr/bin/env bash
# 04 — quantize + quality grid (section 6). WSL2. Resumable: finished cells are skipped,
# existing quantized checkpoints are reused, one failed cell does not stop the grid.
# Usage: bash scripts/04_quality_grid.sh                       (all grid_sizes)
#        QUANTS="bf16 fp8" bash scripts/04_quality_grid.sh qwen2.5-1.5b qwen2.5-3b
source "$(dirname "$0")/common.sh"
if [ "$#" -gt 0 ]; then
  SIZES=("$@")
else
  mapfile -t SIZES < <(python -c "import yaml; print('\n'.join(yaml.safe_load(open('configs/models.yaml'))['grid_sizes']))")
fi
read -r -a QUANTS <<< "${QUANTS:-bf16 fp8 int8 int4}"
CALIB="${CALIB:-data/processed/calib_mix.jsonl}"   # INT4 default; the language ablation is 05

for SIZE in "${SIZES[@]}"; do
  HF="$(hf_id "$SIZE")"
  for Q in "${QUANTS[@]}"; do
    OUT="quality_${SIZE}_${Q}"
    if [ -f "results/raw/${OUT}.json" ]; then echo "[skip] $OUT"; continue; fi
    if ! cell_fits "$SIZE" "$Q"; then echo "[no-fit] $SIZE $Q"; continue; fi
    MODEL="$(model_path "$SIZE" "$Q")"
    if [ "$Q" != "bf16" ] && [ ! -f "$MODEL/config.json" ]; then
      echo "=== quantize $SIZE -> $Q ==="
      EXTRA=()
      if [ "$Q" = "int4" ]; then EXTRA=(--calib "$CALIB"); fi
      if ! python src/quantize.py --model "$HF" --quant "$Q" --out "$MODEL" "${EXTRA[@]}" \
           >> "logs/quantize_${SIZE}_${Q}.log" 2>&1; then
        echo "FAILED quantize $SIZE $Q (logs/quantize_${SIZE}_${Q}.log)"; continue
      fi
    fi
    echo "=== quality $SIZE [$Q] ==="
    python src/quality.py --model "$MODEL" --tokenizer "$HF" --quant "$Q" --size "$SIZE" \
      --backend vllm --out "$OUT" >> "logs/${OUT}.log" 2>&1 \
      || echo "FAILED: $OUT (logs/${OUT}.log)"
  done
done
python src/verdicts.py
python src/decision_table.py
