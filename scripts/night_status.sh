#!/usr/bin/env bash
# Quick status of the overnight run. Usage: bash scripts/night_status.sh
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
echo "=== running processes ==="
pgrep -af 'quality.py|quantize.py|vllm' | grep -v pgrep | head -5 || echo "(none running)"
echo
echo "=== last 15 log lines ==="
tail -15 logs/night_run.log 2>/dev/null
echo
echo "=== completed quality cells ==="
ls -1 results/raw/quality_*.json 2>/dev/null || echo "(none yet)"
echo
echo "=== GPU ==="
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo
echo "=== disk (project) ==="
df -h /mnt/c 2>/dev/null | tail -1
echo "=== disk (models) ==="
du -sh "$HOME/mlse-models" 2>/dev/null
