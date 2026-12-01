#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_CACHE="$HOME/hf-cache"
export HF_HUB_DISABLE_XET=1
mkdir -p "$HF_HUB_CACHE" /mnt/c/Users/masum/gujarati-24gb/logs
setsid nohup "$HOME/venvs/mlse/bin/python" /mnt/c/Users/masum/gujarati-24gb/scripts/predownload7b.py \
  > /mnt/c/Users/masum/gujarati-24gb/logs/predl7b.log 2>&1 < /dev/null &
echo "STARTED pid=$!"
sleep 15
tail -3 /mnt/c/Users/masum/gujarati-24gb/logs/predl7b.log 2>/dev/null || echo "(no output)"
