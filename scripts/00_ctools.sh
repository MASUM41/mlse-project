#!/usr/bin/env bash
# 00 — install the no-sudo C toolchain (gcc + ninja) into $HOME/ctools via
# micromamba, and expose plain cc/gcc/g++ so Triton's compiler probe finds them.
# Run once. No sudo needed. Requires: python3, curl, xz.
set -euo pipefail

if [ -x "$HOME/ctools/bin/gcc" ] && [ -x "$HOME/ctools/bin/ninja" ]; then
  echo "ctools already installed at $HOME/ctools"
else
  echo "=== fetch micromamba ==="
  rm -rf /tmp/mm && mkdir -p /tmp/mm
  curl -Ls -o /tmp/mm/mm.tar.bz2 https://micro.mamba.pm/api/micromamba/linux-64/latest
  # bzip2 may be absent; extract with python
  python3 -c "import tarfile; t=tarfile.open('/tmp/mm/mm.tar.bz2'); t.extractall('/tmp/mm'); t.close()"
  MM=/tmp/mm/bin/micromamba
  export MAMBA_ROOT_PREFIX="$HOME/micromamba"
  echo "=== install gcc + ninja (conda-forge) ==="
  "$MM" create -y -p "$HOME/ctools" -c conda-forge gcc_linux-64 gxx_linux-64 ninja
fi

echo "=== symlink plain names for Triton ==="
cd "$HOME/ctools/bin"
ln -sf x86_64-conda-linux-gnu-cc  cc
ln -sf x86_64-conda-linux-gnu-gcc gcc
ln -sf x86_64-conda-linux-gnu-g++ g++
ln -sf x86_64-conda-linux-gnu-c++ c++
./gcc --version | head -1
./ninja --version

echo "DONE. scripts/common.sh puts this on PATH automatically."
