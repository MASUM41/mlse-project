#!/usr/bin/env bash
# WSL2 GPU environment setup for gujarati-24gb / mlse-project.
# Installs Python 3.12 + vllm 0.34 + llmcompressor inside a venv.
# Run inside WSL:  bash /mnt/c/Users/masum/gujarati-24gb/scripts/wsl_setup.sh
set -euo pipefail

echo "=== OS ==="
cat /etc/os-release | head -2
echo "=== GPU ==="
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || echo "nvidia-smi missing"

echo "=== build tools (needed by Triton/vLLM) ==="
if ! command -v gcc >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
  echo "Installing build-essential + ninja-build (needs sudo password)..."
  sudo apt-get update -qq
  sudo apt-get install -y build-essential ninja-build
else
  echo "build tools present"
fi

PROJ="/mnt/c/Users/masum/gujarati-24gb"
VENV="$HOME/venvs/mlse"

echo "=== installing uv (fast python+venv manager) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "=== creating python 3.12 venv at $VENV ==="
uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
python --version

echo "=== installing GPU stack (this downloads several GB) ==="
uv pip install vllm==0.34.0
uv pip install llmcompressor transformers datasets sacrebleu lm-eval accelerate \
  pandas numpy scipy matplotlib pyyaml huggingface_hub aiohttp

echo "=== freeze ==="
mkdir -p "$PROJ/logs"
pip freeze > "$PROJ/logs/env_freeze_wsl.txt"

echo "=== verify torch sees GPU ==="
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("capability", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else "none")
PY

echo "=== verify vllm import ==="
python -c "import vllm; print('vllm', vllm.__version__)"

echo "DONE. Activate with: source $VENV/bin/activate"
