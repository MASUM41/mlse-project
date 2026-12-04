#!/usr/bin/env bash
# Pre-download bf16 base models so the grid doesn't stall mid-run.
set -euo pipefail
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY="$HOME/venvs/mlse/bin/python"
for M in "Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-3B-Instruct"; do
  echo "=== $M ==="
  "$PY" - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download("$M", allow_patterns=["*.json","*.safetensors","*.txt","*.model"])
print("downloaded", p)
PY
done
