#!/usr/bin/env bash
# Kill any running vLLM / serve_bench / exp3 processes.
pkill -9 -f 'vllm serve' 2>/dev/null
pkill -9 -f serve_bench 2>/dev/null
pkill -9 -f exp3_serving 2>/dev/null
sleep 5
echo "=== remaining ==="
pgrep -af 'vllm|serve_bench|exp3' | grep -v pgrep || echo CLEAR
echo "=== gpu ==="
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader
