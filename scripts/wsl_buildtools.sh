#!/usr/bin/env bash
# Install build tools WITHOUT sudo: pip/uv-installable ninja + a portable GCC.
set -uo pipefail
VENV="$HOME/venvs/mlse"
export PATH="$HOME/.local/bin:$PATH"

echo "=== ninja via uv ==="
uv pip install --python "$VENV/bin/python" ninja 2>&1 | tail -3

echo "=== ninja path ==="
"$VENV/bin/python" -m ninja --version 2>&1 || ls "$VENV/bin/" | grep -i ninja || true

echo "=== try apt (needs password) as info ==="
echo "gcc: $(command -v gcc || echo MISSING)"
echo "cc: $(command -v cc || echo MISSING)"
echo "ninja: $(command -v ninja || echo MISSING)"
