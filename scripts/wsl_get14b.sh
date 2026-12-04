#!/usr/bin/env bash
# Robustly download the 14B model with retries, then quantize + evaluate 14B.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
HF="Qwen/Qwen2.5-14B-Instruct"

echo "=== check current cache size ==="
du -sh ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct 2>/dev/null

echo "=== resilient download (retries, no SSL pinning issues) ==="
export HF_HUB_ENABLE_HF_TRANSFER=0
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
for attempt in range(1, 6):
    try:
        p = snapshot_download(
            "Qwen/Qwen2.5-14B-Instruct",
            allow_patterns=["*.json", "*.safetensors", "*.txt"],
            max_workers=2,
        )
        print("DOWNLOADED", p); break
    except Exception as e:
        print(f"attempt {attempt} failed: {type(e).__name__}: {str(e)[:150]}")
        time.sleep(10)
else:
    raise SystemExit("download failed after 5 attempts")
PY

echo "=== size after download ==="
du -sh ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct 2>/dev/null
echo "DONE"
