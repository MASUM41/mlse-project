#!/usr/bin/env bash
# Move models/ onto the WSL filesystem (large free space) via a symlink.
set -euo pipefail
PROJ="/mnt/c/Users/masum/gujarati-24gb"
TARGET="$HOME/mlse-models"
mkdir -p "$TARGET"
rm -rf "$PROJ/models"
ln -sfn "$TARGET" "$PROJ/models"
echo "models -> $(readlink "$PROJ/models")"
ls -ld "$PROJ/models"
