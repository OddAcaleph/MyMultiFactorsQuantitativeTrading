#!/usr/bin/env bash
set -euo pipefail

repo_root=$(
  cd "$(dirname "${BASH_SOURCE[0]}")/../.." &&
    pwd
)
venv="$repo_root/.venvs/csm_v3_blackwell"
nvidia_root="$venv/lib/python3.11/site-packages/nvidia"

bundled_libraries=$(
  find "$nvidia_root" -mindepth 2 -maxdepth 2 -type d -name lib |
    sort |
    paste -sd: -
)

export LD_LIBRARY_PATH="${bundled_libraries}:/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.4/targets/x86_64-linux/lib"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

exec "$@"
