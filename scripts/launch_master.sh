#!/usr/bin/env bash
# Start master_run.sh detached, so it survives closing the terminal.
# Usage (from PowerShell):
#   wsl -e bash -lc "cd /mnt/c/Users/masum/gujarati-24gb && bash scripts/launch_master.sh"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
mkdir -p logs
if pgrep -f "scripts/master_run.sh" >/dev/null; then echo "already running (pid $(pgrep -f scripts/master_run.sh | head -1))"; exit 1; fi
setsid nohup bash scripts/master_run.sh > logs/master_run_stdout.log 2>&1 < /dev/null &
echo "$!" > logs/master_run.pid
echo "LAUNCHED pid=$!   follow with: bash scripts/master_status.sh"
sleep 20
tail -n 15 logs/master_run.log 2>/dev/null || cat logs/master_run_stdout.log
