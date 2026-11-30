#!/usr/bin/env bash
# Test Qwen2.5 INSTRUCT (correct for translation) vs base.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_instruct.log
M="Qwen/Qwen2.5-1.5B-Instruct"
start_vllm "$M" smoke "$LOG" || true
wait_for_server 8000 "$VPID" "$LOG" >/dev/null 2>&1 || { echo "no server"; tail -15 "$LOG"; exit 1; }
echo "=== instruct chat translation ==="
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"smoke","messages":[{"role":"user","content":"Translate the following English sentence into Gujarati. Reply with only the translation.\n\nEnglish: The cat sat on the mat."}],"max_tokens":100,"temperature":0}' \
  | python3 -c "import sys,json; print(repr(json.load(sys.stdin)['choices'][0]['message']['content'][:300]))"
