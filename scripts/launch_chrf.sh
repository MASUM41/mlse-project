#!/usr/bin/env bash
set -euo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
mkdir -p logs
setsid nohup bash scripts/run_chrf.sh > logs/run_chrf_stdout.log 2>&1 < /dev/null &
echo "STARTED pid=$!"
sleep 25
tail -8 logs/run_chrf_stdout.log 2>/dev/null || echo "(no output yet)"
