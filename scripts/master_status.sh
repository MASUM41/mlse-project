#!/usr/bin/env bash
# What master_run.sh has finished, and what it is doing now. Safe to run any time.
# Usage: bash scripts/master_status.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
ok()  { [ -f "$1" ] && echo "  [x] $2" || echo "  [ ] $2"; }
srv() { [ -f "results/raw/serving_$1_en_gu.csv" ] && head -1 "results/raw/serving_$1_en_gu.csv" | grep -q runaway_rate \
          && echo "  [x] serving $1" || echo "  [ ] serving $1"; }

echo "=== running ==="
pgrep -af 'master_run.sh|vllm serve|quantize.py|quality.py|serve_bench.py' | grep -v pgrep | cut -c1-140 || echo "(nothing running)"
echo
echo "=== last 12 log lines ==="
tail -n 12 logs/master_run.log 2>/dev/null || echo "(no log yet)"
echo
echo "=== serving (current format) ==="
for t in qwen2.5-1.5b_bf16 qwen2.5-3b_bf16 qwen2.5-7b_bf16 \
         qwen2.5-7b_fp8 qwen2.5-7b_int4 qwen2.5-14b_fp8 qwen2.5-14b_int4 \
         qwen2.5-3b_fp8 qwen2.5-3b_int4 qwen2.5-1.5b_fp8 qwen2.5-1.5b_int4 qwen2.5-7b_bf16kvfp8; do srv "$t"; done
echo
echo "=== quality ==="
for s in qwen2.5-1.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b; do
  line=""; for q in bf16 fp8 int8 int4; do
    [ -f "results/raw/quality_${s}_${q}.json" ] && line="$line $q:x" || line="$line $q:."; done
  echo "  $s $line"
done
echo
echo "=== GPU / disk ==="
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null
df -h "$HOME" | tail -1
du -sh "$HOME/mlse-models" 2>/dev/null
