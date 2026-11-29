#!/usr/bin/env bash
# 01 — environment check (section 1). Run inside WSL2 for GPU parts; parts also work on Windows git-bash.
set -euo pipefail
echo "=== nvidia-smi ==="
nvidia-smi || { echo "nvidia-smi not found; in WSL try /usr/lib/wsl/lib/nvidia-smi"; }

echo "=== compute apps (should be empty before a run) ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv || true

echo "=== python / packages ==="
python -c "import sys, torch; print('py', sys.version.split()[0]); print('torch', torch.__version__); print('cuda', torch.version.cuda); print('avail', torch.cuda.is_available()); print('dev', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

echo "=== write env freeze ==="
mkdir -p logs
pip freeze > logs/env_freeze.txt
echo "wrote logs/env_freeze.txt"

echo "=== HEADLESS CHECK ==="
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU idle memory used: ${used} MiB (target < 1024 MiB for a valid memory run)"
