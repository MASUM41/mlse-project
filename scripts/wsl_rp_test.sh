#!/usr/bin/env bash
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_rp.log
HF="Qwen/Qwen2.5-1.5B-Instruct"
start_vllm "$HF" smoke "$LOG"
wait_for_server 8000 "$VPID" "$LOG" >/dev/null 2>&1 || exit 1
python3 - <<'PY'
from transformers import AutoTokenizer
import json, urllib.request
t = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
src = open('data/processed/belebele_flores/devtest_en.txt').read().splitlines()[0]
sys = "You are a professional translator. Translate the user's text. Output ONLY the translation, nothing else."
msg = [{"role":"system","content":sys},{"role":"user","content":f"Translate to Gujarati:\n{src}"}]
p = t.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
for rp in (1.0, 1.15):
    body = {"model":"smoke","prompt":p,"max_tokens":200,"temperature":0,"repetition_penalty":rp,"stop":["\n"]}
    req = urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    o = json.load(urllib.request.urlopen(req))['choices'][0]
    print(f"RP={rp} finish={o['finish_reason']} text={o['text'][:150]!r}")
PY
