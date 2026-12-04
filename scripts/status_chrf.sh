#!/usr/bin/env bash
# status_chrf.sh - two simple bars for the chrF run (work % + time left).
# Read-only: parses result JSONs + logs only; never touches the running job.
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
PY="$HOME/venvs/mlse/bin/python"
TOTAL=12

bar() { local pct=$1 w=$2 i f; f=$(( pct * w / 100 )); (( f>w ))&&f=$w
  printf "["; for((i=0;i<f;i++));do printf "#"; done; for((i=f;i<w;i++));do printf "-"; done; printf "]"; }

# count cells with a REAL chrf result (not "flores_missing")
done_n=$("$PY" - <<'PY' 2>/dev/null
import json, glob
n=0
for f in glob.glob("/mnt/c/Users/masum/gujarati-24gb/results/raw/quality_qwen2.5-*.json"):
    try:
        c=json.load(open(f)).get("chrf",{})
        if "en->gu" in c and c.get("en->gu"):
            n+=1
    except Exception: pass
print(n)
PY
)
done_n=${done_n:-0}

# current cell name from the runner log
cur=$(grep '===' "$ROOT/logs/run_chrf_stdout.log" 2>/dev/null | tail -1 | sed 's/=== //; s/ ===//')

# time from run start (mtime of the runner stdout log)
now=$(date +%s)
[ -f "$ROOT/logs/run_chrf_stdout.log" ] && start=$(stat -c %Y "$ROOT/logs/run_chrf_stdout.log") || start=$now
elapsed=$(( now - start )); (( elapsed<0 ))&&elapsed=0
eh=$(( elapsed/3600 )); em=$(( (elapsed%3600)/60 ))

running=0; pgrep -f 'run_chrf.sh' >/dev/null 2>&1 && running=1

work_pct=$(( done_n * 100 / TOTAL ))
if [ "$running" = "1" ] && [ "$done_n" -gt 0 ] && [ "$done_n" -lt "$TOTAL" ]; then
  rem=$(( elapsed * (TOTAL - done_n) / done_n )); rh=$(( rem/3600 )); rm=$(( (rem%3600)/60 ))
else rh=0; rm=0; fi

echo
if [ "$running" = "1" ]; then
  echo "DONE  $(bar $work_pct 20) ${work_pct}%  (${done_n}/${TOTAL} cells, now: ${cur:-starting})"
  echo "TIME  $(bar $work_pct 20) elapsed ${eh}h ${em}m | remaining ~${rh}h ${rm}m"
else
  echo "DONE  $(bar $work_pct 20) ${work_pct}%  (${done_n}/${TOTAL} cells)  [RUN ENDED]"
  echo "TIME  finished | elapsed ${eh}h ${em}m"
fi
echo
