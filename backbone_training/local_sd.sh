#!/usr/bin/env bash
# Compatibility with earlier lab-59 launch commands.
set -euo pipefail
cd "$(dirname "$0")"
export GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
exec bash docker.sh local start "$@"
