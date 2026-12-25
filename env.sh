#!/usr/bin/env bash
# ==============================================================================
# Part-Edit Unified Workspace Environment
# Usage:
#   export PARTEDIT_ROOT=/path/to/your/data_dir   # e.g. /root/data
#   source ./env.sh
#
# Guarantees that ALL datasets, models, caches, conda envs, temp files, and
# outputs stay inside $PARTEDIT_ROOT (never filling a small system root disk /).
# ==============================================================================
_PE_SRC="${BASH_SOURCE[0]}"
PARTEDIT_REPO_ROOT="$(cd "$(dirname "$_PE_SRC")" && pwd -P)"
export PARTEDIT_REPO_ROOT

if [[ -z "${PARTEDIT_ROOT:-}" ]]; then
    if [[ -n "${PART_EDIT_RESOURCES:-}" ]]; then
        PARTEDIT_ROOT="$PART_EDIT_RESOURCES"
    elif [[ -d /root/data && -w /root/data ]]; then
        PARTEDIT_ROOT="/root/data"
    else
        PARTEDIT_ROOT="$PARTEDIT_REPO_ROOT/workspace"
    fi
fi
export PARTEDIT_ROOT

# Shared resources
export PART_EDIT_RESOURCES="$PARTEDIT_ROOT"
export PARTEDIT_DATA="${PARTEDIT_DATA:-$PARTEDIT_ROOT/datasets}"
export PARTEDIT_MODELS="${PARTEDIT_MODELS:-$PARTEDIT_ROOT/models}"
export PARTEDIT_HF="${PARTEDIT_HF:-$PARTEDIT_ROOT/cache/hf}"
export DATA="$PARTEDIT_DATA"
export BLENDER="${BLENDER:-$PARTEDIT_DATA/blender}"
export REAL="${REAL:-$PARTEDIT_DATA/real}"
export MODELS="$PARTEDIT_MODELS"

# Framework / package / temp caches strictly inside $PARTEDIT_ROOT
export HF_HOME="$PARTEDIT_HF"
export HUGGINGFACE_HUB_CACHE="$PARTEDIT_HF/hub"
export TORCH_HOME="${TORCH_HOME:-$PARTEDIT_ROOT/cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PARTEDIT_ROOT/cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PARTEDIT_ROOT/cache/xdg}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$PARTEDIT_ROOT/cache/conda_pkgs}"
export CONDA_ENVS_DIRS="${CONDA_ENVS_DIRS:-$PARTEDIT_ROOT/envs}"
export TMPDIR="${TMPDIR:-$PARTEDIT_ROOT/tmp}"

# HuggingFace download stability (override HF_ENDPOINT=https://huggingface.co if direct is faster)
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}"

# Multi-GPU DDP / NCCL anti-hang defaults (validated for both 4x4090 and 8x4090)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

partedit_detect_ngpu() {
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}'
    elif command -v nvidia-smi >/dev/null 2>&1; then
        local n
        n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
        if [[ "$n" =~ ^[1-9][0-9]*$ ]]; then echo "$n"; else echo 1; fi
    else
        echo 1
    fi
}
