#!/usr/bin/env bash
# 06 — end-to-end smoke test before any long run. WSL2, ~10 min.
# Usage: bash scripts/06_smoke.sh [qwen2.5-1.5b]
# Prints PASS/FAIL per gate; exit 1 if any gate fails. Do not start the grid until all pass.
source "$(dirname "$0")/common.sh"
set +e
SIZE="${1:-qwen2.5-1.5b}"
HF="$(hf_id "$SIZE")"
FAIL=0
gate() {
  if eval "$2" >/dev/null 2>&1; then echo "  [PASS] $1"; else echo "  [FAIL] $1"; FAIL=1; fi
}
pycheck() { python src/smoke_checks.py "$@"; }

echo "== 1. environment"
gate "headless (idle VRAM under limit)" "require_headless"
gate "vllm importable" "python -c 'import vllm'"
gate "gcc and ninja present" "command -v gcc && command -v ninja"

echo "== 2. quality harness ($SIZE, 100 items per set, vLLM)"
python src/quality.py --model "$HF" --size "$SIZE" --quant bf16 --backend vllm --limit 100 \
  --out "smoke_quality_${SIZE}" --force > logs/smoke_quality.log 2>&1
J="results/raw/smoke_quality_${SIZE}.json"
gate "quality run wrote output" "[ -f $J ]"
gate "Belebele en accuracy > 0.35 (scorer sees passage + options)" "pycheck belebele_acc $J 0.35"
gate "Belebele no-letter-in-top-k < 5%" "pycheck belebele_letters $J 0.05"
gate "English BPB plausible" "pycheck bpb_en $J"
gate "Gujarati skip rate not lopsided vs English (H4 fairness)" "pycheck bpb_fair $J 0.10"

echo "== 3. serving (concurrency 1 and 8, 40 requests)"
LOG=logs/vllm_smoke.log
start_vllm "$HF" smoke "$LOG"
if wait_for_server 8000 "$VPID" "$LOG"; then
  python src/serve_bench.py --model smoke --tokenizer "$HF" --direction "en->gu" --tag smoke \
    --input-source opus100 --sweep 1 8 --warmup 5 --measured 40 --repeats 1 > logs/smoke_serving.log 2>&1
  S=results/raw/serving_smoke_en_gu.csv
  gate "serving wrote output" "[ -f $S ]"
  gate "streaming TTFT below e2e (real TTFT)" "pycheck ttft $S"
  # Smoke = pipeline mechanics on a tiny model, so allow up to 5%. The strict
  # 1% gate (thresholds.yaml) applies to the real grid, where models translate
  # reliably. A small model may loop on an occasional sentence.
  gate "truncation under 5% (pipeline sanity)" "pycheck truncation $S 0.05"
  python src/memory.py --log "$LOG" --validate-model "$SIZE" --validate-quant bf16 > logs/smoke_memory.log 2>&1
  gate "memory model within tolerance of vLLM KV pool" "grep -q \"'status': 'PASS'\" logs/smoke_memory.log"
  rm -f "$S" "results/raw/memory_validation_${SIZE}_bf16.csv"
else
  echo "  [FAIL] vLLM did not start (see $LOG)"; FAIL=1
fi

echo
if [ "$FAIL" = 0 ]; then echo "SMOKE: ALL GATES PASS"; else echo "SMOKE: FAILURES (logs/smoke_*.log)"; exit 1; fi
