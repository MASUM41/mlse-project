#!/usr/bin/env bash
set -euo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
mkdir -p logs results/raw
setsid nohup bash scripts/exp3_serving.sh > logs/exp3_stdout.log 2>&1 < /dev/null &
echo "STARTED pid=$!"
sleep 20
echo "--- log ---"
tail -8 logs/exp3_serving.log 2>/dev/null || echo "(none)"
