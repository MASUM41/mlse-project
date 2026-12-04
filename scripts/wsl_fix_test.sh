#!/usr/bin/env bash
# Verify truncation fix with instruct model + chat template.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_fix_test.log
HF="$(hf_id qwen2.5-1.5b)"
echo "model: $HF"
start_vllm "$HF" smoke "$LOG"
wait_for_server 8000 "$VPID" "$LOG" >/dev/null 2>&1 || { echo "no server"; tail -15 "$LOG"; exit 1; }
python src/serve_bench.py --model smoke --tokenizer "$HF" --direction "en->gu" --tag fixtest \
  --sweep 1 8 --warmup 2 --measured 20 --repeats 1 2>&1 | tail -6
echo "=== truncation ==="
python3 -c "import pandas as pd; d=pd.read_csv('results/raw/serving_fixtest_en_gu.csv'); print(d[['concurrency','truncation_rate','mean_output_tokens','e2e_p95']].to_string())"
