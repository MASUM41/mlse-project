#!/usr/bin/env bash
# Dry-run the first grid cell (1.5B bf16, 20 items) to validate before the night.
set -uo pipefail
ROOT="/mnt/c/Users/masum/gujarati-24gb"; cd "$ROOT"
source scripts/common.sh
HF="$(hf_id qwen2.5-1.5b)"
echo "=== quality 1.5B bf16, limit 20 ==="
timeout 900 python src/quality.py --model "$HF" --tokenizer "$HF" --quant bf16 --size qwen2.5-1.5b \
  --backend vllm --limit 20 --out dryrun_qwen2.5-1.5b_bf16 --force 2>&1 | tail -20
echo "=== result keys ==="
python -c "import json; d=json.load(open('results/raw/dryrun_qwen2.5-1.5b_bf16.json')); print('keys:', list(d.keys())); print('bpb:', d.get('bpb',{}).get('eng_Latn',{}).get('bpb')); print('belebele en:', d.get('belebele',{}).get('eng_Latn',{}).get('accuracy'))"
