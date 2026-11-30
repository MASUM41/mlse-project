#!/usr/bin/env bash
# Install gcc/gxx via micromamba (conda-forge), no sudo required.
set -euo pipefail
MM=/tmp/mm/bin/micromamba
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
"$MM" --version

echo "=== creating env 'ctools' with gcc + ninja ==="
"$MM" create -y -p "$HOME/ctools" -c conda-forge gcc_linux-64 gxx_linux-64 ninja 2>&1 | tail -8

echo "=== verify ==="
ls "$HOME/ctools/bin/" | grep -E 'gcc|g\+\+|cc$|ninja' | head
CTOOLS="$HOME/ctools/bin"
export PATH="$CTOOLS:$PATH"
echo "gcc: $($CTOOLS/x86_64-conda-linux-gnu-gcc --version 2>&1 | head -1)"
echo "ninja: $($CTOOLS/ninja --version 2>&1)"
