#!/usr/bin/env bash
# night_run.sh — unattended overnight quality grid on the 4090.
#
# Order: 1.5B -> 3B -> 7B -> 14B (small first, so a 12h window still yields the
# most results). bf16 per size, then fp8/int8/int4 (quantized inline). Resumable:
# finished cells are skipped; one dead cell does not stop the run. Per-cell
# timeout guards against vLLM hangs. Ends with verdicts + decision table + report.
#
# Usage:  bash scripts/night_run.sh
# Log:    logs/night_run.log   (timestamped progress)
source "$(dirname "$0")/common.sh"

LOG=logs/night_run.log
CELL_TIMEOUT="${CELL_TIMEOUT:-5400}"   # 90 min per quality cell
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "=== NIGHT RUN START ==="
say "GPU: $("$NVSMI" --query-gpu=name,memory.used --format=csv,noheader)"
say "models dir -> $(readlink models 2>/dev/null || echo models)"
say "CELL_TIMEOUT=${CELL_TIMEOUT}s"

# sizes smallest -> largest; 14B bf16 does not fit and is skipped automatically
SIZES=(qwen2.5-1.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b)
QUANTS=(bf16 fp8 int8 int4)
CALIB="${CALIB:-data/processed/calib_mix.jsonl}"

run_cell() {
  local SIZE="$1" Q="$2"
  local OUT="quality_${SIZE}_${Q}"
  local HF; HF="$(hf_id "$SIZE")"
  local MODEL; MODEL="$(model_path "$SIZE" "$Q")"

  if [ -f "results/raw/${OUT}.json" ]; then say "[skip] $OUT (done)"; return 0; fi
  if ! cell_fits "$SIZE" "$Q"; then say "[no-fit] $SIZE $Q (weights exceed budget)"; return 0; fi

  # quantize if needed
  if [ "$Q" != "bf16" ] && [ ! -f "$MODEL/config.json" ]; then
    say "[quantize] $SIZE -> $Q"
    local EXTRA=()
    [ "$Q" = "int4" ] && EXTRA=(--calib "$CALIB")
    if ! timeout "$CELL_TIMEOUT" python src/quantize.py --model "$HF" --quant "$Q" --out "$MODEL" "${EXTRA[@]}" \
         >> "logs/quantize_${SIZE}_${Q}.log" 2>&1; then
      say "[FAIL] quantize $SIZE $Q (logs/quantize_${SIZE}_${Q}.log)"; return 0
    fi
  fi

  say "[quality] $SIZE [$Q] start"
  if timeout "$CELL_TIMEOUT" python src/quality.py --model "$MODEL" --tokenizer "$HF" --quant "$Q" --size "$SIZE" \
       --backend vllm --out "$OUT" --force >> "logs/${OUT}.log" 2>&1; then
    say "[quality] $SIZE [$Q] DONE -> results/raw/${OUT}.json"
  else
    say "[FAIL] quality $SIZE $Q (exit $?; logs/${OUT}.log)"
  fi
}

for SIZE in "${SIZES[@]}"; do
  say "########## SIZE $SIZE ##########"
  for Q in "${QUANTS[@]}"; do
    run_cell "$SIZE" "$Q"
  done
  # free checkpoints for this size to protect the disk (results already saved)
  KEEP="${KEEP_CHECKPOINTS:-0}"
  if [ "$KEEP" != "1" ]; then
    for Q in fp8 int8 int4; do
      d="models/${SIZE}-${Q}"
      [ -d "$d" ] && { say "[cleanup] rm $d"; rm -rf "$d"; }
    done
  fi
done

say "=== STATS ==="
python src/verdicts.py >> "$LOG" 2>&1 || say "[warn] verdicts failed"
python src/decision_table.py >> "$LOG" 2>&1 || say "[warn] decision_table failed"
python src/build_report.py >> "$LOG" 2>&1 || say "[warn] report failed"

say "=== NIGHT RUN END ==="
ls -1 results/raw/quality_*.json 2>/dev/null | tee -a "$LOG"
