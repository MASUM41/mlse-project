#!/usr/bin/env bash
# status_bar.sh — two simple bars: work done % and estimated time left.
# Read-only: only parses logs/CSVs; never touches the running experiment.
# Usage: bash scripts/status_bar.sh

ROOT="/mnt/c/Users/masum/gujarati-24gb"
LOG="$ROOT/logs/master_run.log"
RAW="$ROOT/results/raw"
MODELS="/home/masum/mlse-models"

# ---- cell definitions: name, done-marker
declare -A MARK
CELLS=(quant7int4 serve7int4 serve3fp8 serve3int4 serve15fp8 serve15int4 serve7kvfp8 finalize)
MARK[quant7int4]="$MODELS/qwen2.5-7b-int4/config.json"
MARK[serve7int4]="$RAW/serving_qwen2.5-7b_int4_lm128x64_gu_en.csv"
MARK[serve3fp8]="$RAW/serving_qwen2.5-3b_fp8_lm128x64_gu_en.csv"
MARK[serve3int4]="$RAW/serving_qwen2.5-3b_int4_lm128x64_gu_en.csv"
MARK[serve15fp8]="$RAW/serving_qwen2.5-1.5b_fp8_lm128x64_gu_en.csv"
MARK[serve15int4]="$RAW/serving_qwen2.5-1.5b_int4_lm128x64_gu_en.csv"
MARK[finalize]="$ROOT/results/tables/decision_table.csv"

bar() { # pct width
  local pct=$1 width=$2 i filled
  filled=$(( pct * width / 100 )); (( filled > width )) && filled=$width
  printf "["
  for ((i=0;i<filled;i++)); do printf "#"; done
  for ((i=filled;i<width;i++)); do printf "-"; done
  printf "]"
}

# ---- done count
done_n=0
for c in "${CELLS[@]}"; do
  [ -f "${MARK[$c]}" ] && done_n=$((done_n+1))
done

# ---- KV ablation marker (tag can vary) -> count as its own cell if any file exists
kv_done=0
ls "$RAW"/serving_qwen2.5-7b_bf16*kvfp8* >/dev/null 2>&1 && kv_done=1
[ $kv_done -eq 1 ] && done_n=$((done_n+1))

total=${#CELLS[@]}

# ---- is the master run still alive?
running=0
pgrep -f 'master_run.sh' >/dev/null 2>&1 && running=1

# ---- current cell progress: newest serving run log
curlog=$(ls -t "$ROOT"/logs/serving_qwen2.5-*.run.log 2>/dev/null | head -1)
cur_frac=0 cur_name="(none)"
if [ -n "$curlog" ]; then
  cur_name=$(basename "$curlog" .run.log | sed 's/^serving_//')
  levels=$(grep -c '^conc=' "$curlog" 2>/dev/null); levels=${levels:-0}
  cur_frac=$(( levels * 100 / 24 ))   # 24 levels per serving cell
  (( cur_frac > 99 )) && cur_frac=99
fi

work_pct=$(( (done_n * 100 + cur_frac) / total ))
(( work_pct > 99 )) && work_pct=99

# ---- time math (start = last MASTER RUN START line, i.e. the current run)
start_str=$(grep 'MASTER RUN START' "$LOG" 2>/dev/null | tail -1 | grep -oE '\[[^]]+\]' | tr -d '[]')
now=$(date +%s)
start=$(date -d "$(date +%Y)-$start_str" +%s 2>/dev/null || echo $now)
elapsed=$(( now - start )); (( elapsed < 0 )) && elapsed=0
eh=$(( elapsed / 3600 )); em=$(( (elapsed % 3600) / 60 ))

if [ "$work_pct" -gt 0 ] && [ "$done_n" -lt "$total" ]; then
  rem=$(( elapsed * (100 - work_pct) / work_pct ))
else
  rem=0
fi
rh=$(( rem / 3600 )); rm=$(( (rem % 3600) / 60 ))

echo
if [ "$running" = "0" ]; then
  echo "WORK  $(bar $work_pct 20) ${work_pct}%  (${done_n}/${total} steps)  [RUN ENDED]"
  echo "TIME  finished  | elapsed ${eh}h ${em}m"
  [ "$done_n" -lt "$total" ] && echo "      note: ${cur_name} did not complete"
else
  echo "WORK  $(bar $work_pct 20) ${work_pct}%  (${done_n}/${total} steps, now: $cur_name)"
  echo "TIME  $(bar $work_pct 20) elapsed ${eh}h ${em}m | remaining ~${rh}h ${rm}m"
fi
echo
