#!/usr/bin/env bash
# See what the model actually outputs (base vs instruct) to diagnose truncation.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_diag.log
HF="$(hf_id qwen2.5-1.5b)"
start_vllm "$HF" smoke "$LOG" || true
wait_for_server 8000 "$VPID" "$LOG" >/dev/null 2>&1 || { echo "no server"; exit 1; }
echo "=== completion-style prompt ==="
curl -sf http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"smoke","prompt":"Translate the following English sentence into Gujarati.\n\nEnglish: The cat sat on the mat.\nGujarati:","max_tokens":60,"temperature":0}' \
  | python3 -c "import sys,json; print(repr(json.load(sys.stdin)['choices'][0]['text'][:300]))"
echo "=== chat-style prompt ==="
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"smoke","messages":[{"role":"user","content":"Translate to Gujarati: The cat sat on the mat."}],"max_tokens":60,"temperature":0}' \
  | python3 -c "import sys,json; print(repr(json.load(sys.stdin)['choices'][0]['message']['content'][:300]))"
