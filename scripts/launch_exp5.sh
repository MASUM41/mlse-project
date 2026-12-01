#!/usr/bin/env bash
# Exp 5 driver — calibration-language ablation (H5) on 7B INT4.
set -euo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
mkdir -p logs results/raw
setsid nohup bash scripts/05_calibration.sh qwen2.5-7b > logs/exp5_stdout.log 2>&1 < /dev/null &
echo "STARTED pid=$!"
sleep 20
echo "--- log ---"
tail -10 logs/exp5_stdout.log 2>/dev/null || echo "(none)"
