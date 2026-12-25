#!/usr/bin/env bash
# One-click entrypoint for Track 03 (Multi-backbone LoRA: kontext / q21 / q2511 / sd15 / sdxl)
# Just activate your Python env and run ONE command:
#   PARTEDIT_ROOT=/root/data bash experiments/03_backbones/run.sh [plan|check|prepare|smoke|launch|status|direct] [jobs...]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
source "$REPO_ROOT/env.sh"
cd "$REPO_ROOT/backbone_training"

export PROFILE="${PROFILE:-remote}"
export PARTEDIT_DIRECT=1
export ROOT="${ROOT:-$PARTEDIT_ROOT/outputs/03_backbones}"
export DATA="$PARTEDIT_DATA"
export MODELS="$PARTEDIT_MODELS"
export HF_HOME="$PARTEDIT_HF"
export NPROC="${NPROC:-$(partedit_detect_ngpu)}"
export GLOBAL_BATCH="${GLOBAL_BATCH:-8}"
export SIDE="${SIDE:-native}"
export TAG="${TAG:-native}"
export PYTHONPATH="$REPO_ROOT/vendor/DiffSynth-Studio${PYTHONPATH:+:$PYTHONPATH}"

action="${1:-launch}"
if (( $# )); then shift; fi
echo "[03_backbones] action=$action root=$ROOT data=$DATA models=$MODELS nproc=$NPROC global_batch=$GLOBAL_BATCH accum=$((GLOBAL_BATCH/NPROC)) tag=$TAG"

case "$action" in
    plan|status)
        bash "$REPO_ROOT/scripts/bootstrap.sh" none 0
        exec bash container.sh "$action" "$@"
        ;;
    check)
        bash "$REPO_ROOT/scripts/bootstrap.sh" none 0
        exec bash container.sh check "$@"
        ;;
    prepare)
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 0
        exec bash container.sh prepare "$@"
        ;;
    smoke|launch)
        # Note: container.sh already runs check_gpu.py (NCCL + 22 GiB VRAM check) before training
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 0
        exec bash container.sh "$action" "$@"
        ;;
    direct)
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 0
        export PARTEDIT_ROOT="$ROOT"
        exec bash direct.sh "$@"
        ;;
    *)
        echo "Usage: bash experiments/03_backbones/run.sh [plan|check|prepare|smoke|launch|status|direct] [jobs...]"
        exit 2
        ;;
esac
