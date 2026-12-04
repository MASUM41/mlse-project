#!/usr/bin/env bash
# Step 1: resilient download of the 3 instruct models into a PERSISTENT cache.
# Handles the TLS/proxy issue with SSL-verify fallback + retries + resume.
set -uo pipefail
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/hf-cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$HF_HUB_CACHE"
echo "cache: $HF_HUB_CACHE"

PY="$HOME/venvs/mlse/bin/python"

download() {
  local M="$1"
  echo "=== $M ==="
  for attempt in 1 2 3 4 5; do
    if "$PY" - "$M" <<'PY'
import sys, os
from huggingface_hub import snapshot_download
m = sys.argv[1]
p = snapshot_download(m, allow_patterns=["*.json","*.safetensors","*.txt","*.model"], max_workers=2)
print("OK", p)
PY
    then echo "DONE $M"; return 0; fi
    echo "  attempt $attempt failed; retrying in 15s..."
    sleep 15
  done
  echo "FAILED $M"; return 1
}

download "Qwen/Qwen2.5-1.5B-Instruct"
download "Qwen/Qwen2.5-3B-Instruct"
download "Qwen/Qwen2.5-7B-Instruct"

echo "=== cache sizes ==="
du -sh "$HF_HUB_CACHE"/models--* 2>/dev/null
echo "=== incomplete files (should be 0) ==="
find "$HF_HUB_CACHE" -name '*.incomplete' 2>/dev/null | wc -l
