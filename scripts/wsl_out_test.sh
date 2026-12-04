#!/usr/bin/env bash
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
LOG=/tmp/vllm_out.log
HF="Qwen/Qwen2.5-1.5B-Instruct"
start_vllm "$HF" smoke "$LOG"
wait_for_server 8000 "$VPID" "$LOG" >/dev/null 2>&1 || exit 1
python3 -c "
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('$HF')
import json,urllib.request
p=t.apply_chat_template([{'role':'user','content':'Translate the following English sentence into Gujarati.\n\nEnglish: '+open('data/processed/belebele_flores/devtest_en.txt').read().splitlines()[0]}],tokenize=False,add_generation_prompt=True)
req=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=json.dumps({'model':'smoke','prompt':p,'max_tokens':300,'temperature':0}).encode(),headers={'Content-Type':'application/json'})
out=json.load(urllib.request.urlopen(req))['choices'][0]
print('FINISH:',out['finish_reason'])
print('NTOK:',out.get('usage',{}))
print('TEXT:',repr(out['text'][:400]))
"
