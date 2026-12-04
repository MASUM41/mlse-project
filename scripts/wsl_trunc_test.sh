#!/usr/bin/env bash
# Test truncation fix: does the model stop before max_tokens now?
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"
cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_trunc_test.log
HF="$(hf_id qwen2.5-1.5b)"
start_vllm "$HF" smoke "$LOG"
if ! wait_for_server 8000 "$VPID" "$LOG"; then echo "server failed"; tail -20 "$LOG"; exit 1; fi
python src/serve_bench.py --model smoke --tokenizer "$HF" --direction "en->gu" --tag truncfix \
  --sweep 1 --warmup 2 --measured 10 --repeats 1 2>&1 | tail -8
echo "=== csv ==="
cat results/raw/serving_truncfix_en_gu.csv
