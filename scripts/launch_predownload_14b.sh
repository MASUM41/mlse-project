#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_CACHE="$HOME/hf-cache"
export HF_HUB_DISABLE_XET=1
mkdir -p /mnt/c/Users/masum/gujarati-24gb/logs
setsid nohup "$HOME/venvs/mlse/bin/python" /mnt/c/Users/masum/gujarati-24gb/scripts/predownload_14b.py \
  > /mnt/c/Users/masum/gujarati-24gb/logs/predl14b.log 2>&1 < /dev/null &
echo "STARTED pid=$!"
sleep 15
tail -4 /mnt/c/Users/masum/gujarati-24gb/logs/predl14b.log 2>/dev/null || echo "(none)"
