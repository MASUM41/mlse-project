#!/usr/bin/env bash
# status_chrf.sh — two simple bars for the chrF run (work % + time left).
# Read-only: parses logs only; never touches the running job.
# Usage: bash scripts/status_chrf.sh
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
OUTLOG="$ROOT/logs/run_chrf_stdout.log"

TOTAL=12   # 3 sizes x 4 quants

bar() { local pct=$1 w=$2 i f; f=$(( pct * w / 100 )); (( f>w ))&&f=$w
  printf "["; for((i=0;i<f;i++));do printf "#"; done; for((i=f;i<w;i++));do printf "-"; done; printf "]"; }

done_n=$(grep -c '  ok' "$OUTLOG" 2>/dev/null); done_n=${done_n:-0}
cur=$(grep '===' "$OUTLOG" 2>/dev/null | tail -1 | sed 's/=== //; s/ ===//')
cur_log=""
cur_size=$(echo "$cur" | grep -oE 'qwen2\.5-[0-9.]+b')
cur_q=$(echo "$cur" | grep -oE '\[[a-z0-9]+\]' | tr -d '[]')
[ -n "$cur_size" ] && [ -n "$cur_q" ] && cur_log="$ROOT/logs/chrf_${cur_size}_${cur_q}.log"

# inside-cell: 0..2 directions scored
dir_n=0
[ -n "$cur_log" ] && { dir_n=$(grep -c 'chrF++' "$cur_log" 2>/dev/null); dir_n=${dir_n:-0}; }
cur_frac=$(( dir_n * 50 ))

work_pct=$(( (done_n * 100 + cur_frac) / TOTAL ))
(( work_pct > 99 )) && work_pct=99
running=0; pgrep -f 'run_chrf.sh' >/dev/null 2>&1 && running=1

# time from run start (file creation) 
now=$(date +%s)
if [ -f "$OUTLOG" ]; then start=$(stat -c %Y "$OUTLOG"); else start=$now; fi
elapsed=$(( now - start )); (( elapsed<0 ))&&elapsed=0
eh=$(( elapsed/3600 )); em=$(( (elapsed%3600)/60 ))
if [ "$work_pct" -gt 0 ] && [ "$running" = "1" ]; then
  rem=$(( elapsed * (100 - work_pct) / work_pct )); rh=$(( rem/3600 )); rm=$(( (rem%3600)/60 ))
else rh=0; rm=0; fi

echo
if [ "$running" = "1" ]; then
  echo "WORK  $(bar $work_pct 20) ${work_pct}%  (${done_n}/${TOTAL} cells, now: ${cur:-starting})"
  echo "TIME  $(bar $work_pct 20) elapsed ${eh}h ${em}m | remaining ~${rh}h ${rm}m"
else
  echo "WORK  $(bar $work_pct 20) ${work_pct}%  (${done_n}/${TOTAL} cells)  [RUN ENDED]"
  echo "TIME  finished | elapsed ${eh}h ${em}m"
fi
echo
