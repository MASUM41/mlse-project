#!/usr/bin/env bash
# Install gcc without sudo using uv's toolchain or pip wheels.
set -uo pipefail
VENV="$HOME/venvs/mlse"
export PATH="$HOME/.local/bin:$PATH"

echo "=== try pip gcc packagers ==="
uv pip install --python "$VENV/bin/python" "gcc" 2>&1 | tail -3 || true

echo "=== check for conda-style compilers ==="
for pkg in gcc_linux-64 gxx_linux-64; do
  echo "trying $pkg..."
done

echo "=== fallback: download a static gcc via conda-forge micromamba ==="
if ! command -v gcc >/dev/null 2>&1; then
  echo "no gcc yet"
fi

echo "=== final ==="
echo "gcc: $(command -v gcc || echo MISSING)"
echo "$VENV/bin/python -m ninja --version 2>/dev/null && echo ninja-ok" || true
