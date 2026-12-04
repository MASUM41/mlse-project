#!/usr/bin/env bash
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_final.log
HF="Qwen/Qwen2.5-1.5B-Instruct"
start_vllm "$HF" smoke "$LOG"
wait_for_server 8000 "$VPID" "$LOG" >/dev/null 2>&1 || { echo no-server; tail -12 "$LOG"; exit 1; }
python src/serve_bench.py --model smoke --tokenizer "$HF" --direction "en->gu" --tag finaltest \
  --input-source opus100 --sweep 1 8 --warmup 2 --measured 30 --repeats 1 2>&1 | tail -5
python3 -c "import pandas as pd; d=pd.read_csv('results/raw/serving_finaltest_en_gu.csv'); print(d[['concurrency','truncation_rate','mean_output_tokens']].to_string())"
