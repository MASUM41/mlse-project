#!/usr/bin/env bash
# master_run.sh — the whole remaining GPU workload, unattended, OFFLINE. WSL2.
#
# Everything resumes: a step whose result already exists is skipped, and a failed step is
# logged and the run moves on. Ordered by value, so stopping early still leaves a usable set:
#   1  BF16 serving 1.5B / 3B / 7B          (replaces the invalid 768-cap runs; H3, runaway rate, knee)
#   2  7B   fp8 + int4: quantize -> serve   (quality cells already exist)
#   3  14B  fp8 / int4 / int8: quantize -> quality -> serve (fp8, int4)   <- needs 14B to fit via quantization
#   4  3B and 1.5B fp8 + int4 serving       (SMALL_QUANT_SERVING=0 to skip)
#   5  FP8 KV-cache ablation on 7B BF16     (KV_ABLATION=0 to skip)
#   6  calibration ablation (H5)            (skips: results already exist)
#   7  verdicts + decision table + report + plots
#
# No internet: HF_HUB_OFFLINE=1, weights come from ~/hf-cache. chrF is skipped automatically
# (FLORES not downloaded); calibration stays on the existing sets in data/processed/.
#
# Usage:   bash scripts/master_run.sh            (use scripts/launch_master.sh to detach)
#          DRY_RUN=1 bash scripts/master_run.sh  (print the plan, run nothing)
# Env:     SERVE_QUANTS="fp8 int4"  quants served for 7B/14B (int8 is quality-only)
#          SIZES_SERVE_BF16="qwen2.5-1.5b qwen2.5-3b qwen2.5-7b"
# Log:     logs/master_run.log
source "$(dirname "$0")/common.sh"
set +e
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
DRY_RUN="${DRY_RUN:-0}"
LOG=logs/master_run.log
SERVE_QUANTS="${SERVE_QUANTS:-fp8 int4}"
SIZES_SERVE_BF16="${SIZES_SERVE_BF16:-qwen2.5-1.5b qwen2.5-3b qwen2.5-7b}"
SMALL_QUANT_SERVING="${SMALL_QUANT_SERVING:-1}"
KV_ABLATION="${KV_ABLATION:-1}"
CALIB="${CALIB:-data/processed/calib_mix.jsonl}"
QUANTIZE_TIMEOUT="${QUANTIZE_TIMEOUT:-10800}"
QUALITY_TIMEOUT="${QUALITY_TIMEOUT:-7200}"

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
FAILED=()
fail() { say "[FAIL] $*"; FAILED+=("$*"); }

# ---------------------------------------------------------------- helpers
have_ckpt()    { [ -f "$(model_path "$1" "$2")/config.json" ]; }
have_quality() { [ -f "results/raw/quality_$1_$2.json" ]; }
have_serving() { local f="results/raw/serving_${1}_${2}${3:-}_en_gu.csv"; [ -f "$f" ] && head -1 "$f" | grep -q runaway_rate; }

gpu_cleanup() {
  pkill -f "vllm serve" 2>/dev/null
  pkill -f "EngineCore" 2>/dev/null
  local i used
  for i in $(seq 1 30); do
    used=$("$NVSMI" --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [ "${used:-99999}" -lt 1024 ] && return 0
    sleep 2
  done
  say "[warn] GPU still holds ${used} MiB after cleanup"
}

ensure_ckpt() {   # size quant
  local SIZE="$1" Q="$2" M HF EXTRA=()
  have_ckpt "$SIZE" "$Q" && return 0
  cell_fits "$SIZE" "$Q" || { say "[no-fit] $SIZE $Q"; return 1; }
  M="$(model_path "$SIZE" "$Q")"; HF="$(hf_id "$SIZE")"
  [ "$Q" = "int4" ] && EXTRA=(--calib "$CALIB")
  say "[quantize] $SIZE -> $Q"
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  gpu_cleanup
  if ! timeout "$QUANTIZE_TIMEOUT" python src/quantize.py --model "$HF" --quant "$Q" --out "$M" "${EXTRA[@]}" \
       >> "logs/quantize_${SIZE}_${Q}.log" 2>&1; then
    fail "quantize $SIZE $Q (logs/quantize_${SIZE}_${Q}.log)"; return 1
  fi
  say "[quantize] $SIZE $Q done ($(du -sh "$M" 2>/dev/null | cut -f1))"
}

run_quality() {   # size quant
  local SIZE="$1" Q="$2" HF M OUT
  have_quality "$SIZE" "$Q" && { say "[skip] quality $SIZE $Q"; return 0; }
  cell_fits "$SIZE" "$Q" || { say "[no-fit] quality $SIZE $Q"; return 0; }
  have_ckpt "$SIZE" "$Q" || ensure_ckpt "$SIZE" "$Q" || return 1
  HF="$(hf_id "$SIZE")"; M="$(model_path "$SIZE" "$Q")"; OUT="quality_${SIZE}_${Q}"
  say "[quality] $SIZE $Q"
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  gpu_cleanup
  if timeout "$QUALITY_TIMEOUT" python src/quality.py --model "$M" --tokenizer "$HF" --quant "$Q" --size "$SIZE" \
       --backend vllm --out "$OUT" >> "logs/${OUT}.log" 2>&1; then
    say "[quality] $SIZE $Q done"
  else
    fail "quality $SIZE $Q (logs/${OUT}.log)"
  fi
}

run_serving() {   # size quant [kv]
  local SIZE="$1" Q="$2" KV="${3:-auto}" TAGSUF=""
  [ "$KV" != auto ] && TAGSUF="kv${KV}"
  have_serving "$SIZE" "$Q" "$TAGSUF" && { say "[skip] serving $SIZE $Q $KV"; return 0; }
  cell_fits "$SIZE" "$Q" || { say "[no-fit] serving $SIZE $Q"; return 0; }
  if [ "$Q" != bf16 ]; then have_ckpt "$SIZE" "$Q" || ensure_ckpt "$SIZE" "$Q" || return 1; fi
  say "[serving] $SIZE $Q kv=$KV"
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  gpu_cleanup
  if bash scripts/03_serving.sh "$SIZE" "$Q" "$KV" >> "logs/serving_${SIZE}_${Q}${TAGSUF}.run.log" 2>&1; then
    have_serving "$SIZE" "$Q" "$TAGSUF" && say "[serving] $SIZE $Q $KV done" || fail "serving $SIZE $Q $KV produced no current-format result"
  else
    fail "serving $SIZE $Q $KV (logs/serving_${SIZE}_${Q}${TAGSUF}.run.log)"
  fi
  gpu_cleanup
}

preflight() {
  say "--- preflight ---"
  local ok=1 s
  for s in 1.5B 3B 7B 14B; do
    if python - "Qwen/Qwen2.5-${s}-Instruct" >/dev/null 2>&1 <<'PY'
import sys
from transformers import AutoConfig, AutoTokenizer
AutoConfig.from_pretrained(sys.argv[1]); AutoTokenizer.from_pretrained(sys.argv[1])
PY
    then say "  offline model ok: Qwen2.5-${s}-Instruct"; else say "  MISSING offline: Qwen2.5-${s}-Instruct"; ok=0; fi
  done
  for f in data/processed/belebele_eng_Latn.jsonl data/processed/belebele_guj_Gujr.jsonl "$CALIB" \
           data/processed/belebele_flores/devtest_en.txt data/processed/belebele_flores/devtest_gu.txt; do
    [ -f "$f" ] && say "  data ok: $f" || { say "  MISSING data: $f"; ok=0; }
  done
  local free_gb; free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
  say "  disk free in WSL home: ${free_gb} GB (need ~120)"; [ "${free_gb:-0}" -lt 120 ] && ok=0
  say "  RAM: $(awk '/MemTotal/{printf "%.0f GB total", $2/1024/1024}' /proc/meminfo)"
  require_headless >/dev/null 2>&1 && say "  GPU idle" || { say "  GPU NOT idle (close apps using the 4090)"; ok=0; }
  [ "$ok" = 1 ]
}

# ---------------------------------------------------------------- run
say "=== MASTER RUN START (DRY_RUN=$DRY_RUN) ==="
say "GPU: $("$NVSMI" --query-gpu=name,memory.total --format=csv,noheader)"
say "offline=1 serve_quants='$SERVE_QUANTS' bf16_sizes='$SIZES_SERVE_BF16' small_quant=$SMALL_QUANT_SERVING kv_ablation=$KV_ABLATION"

if [ "$DRY_RUN" != 1 ]; then
  preflight || { say "preflight failed: fix the items above, then rerun (nothing was started)"; exit 1; }
fi

say "##### 1. BF16 serving #####"
for S in $SIZES_SERVE_BF16; do run_serving "$S" bf16; done

say "##### 2. 7B quantized serving #####"
for Q in $SERVE_QUANTS; do run_serving qwen2.5-7b "$Q"; done

if [ "${SKIP_14B:-1}" != 1 ]; then
  say "##### 3. 14B: quantize, quality, serving #####"
  for Q in fp8 int4 int8; do
    run_quality qwen2.5-14b "$Q"
    case " $SERVE_QUANTS " in *" $Q "*) run_serving qwen2.5-14b "$Q" ;; esac
  done
else
  say "##### 3. 14B: skipped (SKIP_14B=1; bf16 exceeds 24 GB budget) #####"
fi

if [ "$SMALL_QUANT_SERVING" = 1 ]; then
  say "##### 4. 3B and 1.5B quantized serving #####"
  for S in qwen2.5-3b qwen2.5-1.5b; do for Q in $SERVE_QUANTS; do run_serving "$S" "$Q"; done; done
fi

if [ "$KV_ABLATION" = 1 ]; then
  say "##### 5. FP8 KV-cache ablation (7B BF16) #####"
  run_serving qwen2.5-7b bf16 fp8
fi

say "##### 6. calibration ablation (H5; existing results are skipped) #####"
if [ "$DRY_RUN" = 1 ]; then say "[dry] bash scripts/05_calibration.sh qwen2.5-7b"; else
  bash scripts/05_calibration.sh qwen2.5-7b >> "$LOG" 2>&1 || fail "calibration ablation"
fi

say "##### 7. finalize #####"
if [ "$DRY_RUN" != 1 ]; then
  gpu_cleanup
  python src/verdicts.py >> "$LOG" 2>&1 || fail "verdicts"
  python src/decision_table.py >> "$LOG" 2>&1 || fail "decision_table"
  python src/build_report.py >> "$LOG" 2>&1 || fail "build_report"
  python src/plots.py --corpus belebele_flores >> "$LOG" 2>&1 || say "[warn] plots failed (non-critical)"
fi

say "=== MASTER RUN END: ${#FAILED[@]} failed step(s) ==="
for f in "${FAILED[@]}"; do say "  - $f"; done
bash scripts/master_status.sh | tee -a "$LOG"
