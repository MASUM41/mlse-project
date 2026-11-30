#!/usr/bin/env bash
# Launch night_run.sh fully detached so it survives the terminal closing.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
rm -f results/raw/dryrun_qwen2.5-1.5b_bf16.json
mkdir -p logs
setsid nohup bash scripts/night_run.sh > logs/night_run_stdout.log 2>&1 < /dev/null &
PID=$!
echo "$PID" > logs/night_run.pid
echo "LAUNCHED_PID=$PID"
sleep 8
echo "--- early night_run.log ---"
head -25 logs/night_run.log 2>/dev/null || echo "(no log yet)"
