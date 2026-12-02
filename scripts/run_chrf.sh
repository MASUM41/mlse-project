#!/usr/bin/env bash
# Run chrF (FLORES) for every quality cell; build missing quantized checkpoints
# on demand; merge chrF into the existing per-cell JSONs.
# Per-cell timeout guards against vLLM generation hangs (seen on fp8).
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
CALIB="${CALIB:-data/processed/calib_mix.jsonl}"
CELL_TIMEOUT="${CELL_TIMEOUT:-1500}"   # 25 min per quality cell

for SIZE in qwen2.5-1.5b qwen2.5-3b qwen2.5-7b; do
  HF="$(hf_id "$SIZE")"
  # order: bf16 + int4 first (H4 headline pair), fp8/int8 last (fp8 has hung before)
  for Q in bf16 int4 fp8 int8; do
    OUT="quality_${SIZE}_${Q}"
    MODEL="$HF"
    if [ "$Q" != "bf16" ]; then
      MODEL="models/${SIZE}-${Q}"
      if [ ! -f "$MODEL/config.json" ]; then
        echo "=== quantize $SIZE -> $Q ==="
        EXTRA=(); [ "$Q" = "int4" ] && EXTRA=(--calib "$CALIB")
        timeout 2400 python src/quantize.py --model "$HF" --quant "$Q" --out "$MODEL" "${EXTRA[@]}" \
          >> "logs/quantize_${SIZE}_${Q}.log" 2>&1 || { echo "  quant FAIL"; continue; }
      fi
    fi
    echo "=== chrF $SIZE [$Q] ==="
    # skip if a real chrf result already exists (merge would preserve it anyway)
    if python3 -c "import json,sys;d=json.load(open('results/raw/$OUT.json'));c=d.get('chrf',{});sys.exit(0 if ('en->gu' in c and not c.get('skipped')) else 1)" 2>/dev/null; then
      echo "  [skip] already has chrF"; continue
    fi
    if timeout "$CELL_TIMEOUT" python src/quality.py --model "$MODEL" --tokenizer "$HF" --quant "$Q" --size "$SIZE" \
         --metrics chrf --backend vllm --out "$OUT" --merge >> "logs/chrf_${SIZE}_${Q}.log" 2>&1; then
      echo "  ok"
    else
      echo "  FAIL/TIMEOUT (logs/chrf_${SIZE}_${Q}.log)"
    fi
    # kill any stranded vLLM worker before the next cell
    pkill -9 -f 'vllm' 2>/dev/null; sleep 5
  done
done
echo "CHRF DONE"
