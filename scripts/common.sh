#!/usr/bin/env bash
# Shared helpers for the GPU scripts (WSL2). Source, don't run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VENV="${VENV:-$HOME/venvs/mlse}"
if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
# No-sudo C toolchain (conda-forge gcc/ninja) for Triton JIT. See wsl_install_ctools.sh.
CTOOLS="${CTOOLS:-$HOME/ctools/bin}"
if [ -d "$CTOOLS" ]; then
  export PATH="$CTOOLS:$PATH"
  # conda-forge gcc is prefixed; expose plain cc/gcc for Triton's compiler probe.
  export CC="${CC:-$CTOOLS/x86_64-conda-linux-gnu-gcc}"
  export CXX="${CXX:-$CTOOLS/x86_64-conda-linux-gnu-g++}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.triton/cache}"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
# Point HF/vLLM at the persistent cache populated by scripts/predownload.py,
# and disable the Xet backend (it hangs on this network -> plain HTTPS works).
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/hf-cache}"
export HF_HUB_DISABLE_XET=1
mkdir -p logs results/raw
# Quantized checkpoints are large (14B fp8 ~15GB). The project dir lives on the
# Windows C: drive (~60GB free); the WSL filesystem has ~900GB. Put checkpoints
# on the WSL disk by default, and symlink models/ -> there so the relative
# "models/<size>-<quant>" paths in scripts keep working.
MODELS_DIR="${MODELS_DIR:-$HOME/mlse-models}"
mkdir -p "$MODELS_DIR"
if [ ! -e models ]; then ln -sfn "$MODELS_DIR" models; fi
NVSMI="$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)"

# Refuse memory/latency work unless the GPU is idle (headless rule, thresholds.yaml).
require_headless() {
  local used max_mib
  used=$("$NVSMI" --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  max_mib=$(python -c "import yaml; print(int(yaml.safe_load(open('configs/thresholds.yaml'))['memory']['headless_max_idle_gb'] * 1024))")
  echo "idle VRAM: ${used} MiB (limit ${max_mib} MiB)"
  if [ "$used" -gt "$max_mib" ]; then
    echo "NOT HEADLESS: memory/latency results would be invalid."
    echo "Set ALLOW_NOT_HEADLESS=1 to run anyway (smoke only)."
    if [ "${ALLOW_NOT_HEADLESS:-0}" != "1" ]; then return 2; fi
  fi
}

# Grid id (configs/models.yaml) -> HF id
hf_id() {
  python -c "import yaml, sys; print(yaml.safe_load(open('configs/models.yaml'))['models'][sys.argv[1]]['hf_id'])" "$1"
}

# Where a (size, quant) cell is loaded from
model_path() {
  if [ "$2" = "bf16" ]; then hf_id "$1"; else echo "models/$1-$2"; fi
}

# Exit 0 if the cell's weights fit the 4090 budget at all (14B bf16 does not).
cell_fits() {
  python src/fits.py "$1" "$2"
}

wait_for_server() {
  local port="$1" pid="$2" log="$3" i
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "server up after ${i}s"; return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "vLLM exited; tail of $log:"; tail -30 "$log"; return 1
    fi
    sleep 1
  done
  echo "timeout waiting for vLLM"; return 1
}

# Start vLLM in the background; sets VPID. Args: model served_name log [extra args...]
start_vllm() {
  local model="$1" name="$2" log="$3"; shift 3
  local util
  util=$(python -c "import yaml; print(yaml.safe_load(open('configs/experiments.yaml'))['serving']['vllm']['gpu_memory_utilization'])")
  vllm serve "$model" --served-model-name "$name" \
    --gpu-memory-utilization "$util" --max-model-len 4096 --max-num-seqs 256 \
    --no-enable-prefix-caching --seed 0 "$@" > "$log" 2>&1 &
  VPID=$!
  trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null || true' EXIT
}
