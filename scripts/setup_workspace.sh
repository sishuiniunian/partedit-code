#!/usr/bin/env bash
# Initialize $PARTEDIT_ROOT directory layout and symlink any pre-cached local models.
# Usage: bash scripts/setup_workspace.sh [PARTEDIT_ROOT]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -n "${1:-}" ]]; then
    export PARTEDIT_ROOT="$1"
fi
source "$REPO_ROOT/env.sh"

mkdir -p \
    "$PARTEDIT_DATA/blender" \
    "$PARTEDIT_DATA/real" \
    "$PARTEDIT_MODELS/black-forest-labs" \
    "$PARTEDIT_MODELS/metrics" \
    "$PARTEDIT_ROOT/outputs/01_flux_fill" \
    "$PARTEDIT_ROOT/outputs/02_real_bench" \
    "$PARTEDIT_ROOT/outputs/03_backbones" \
    "$CONDA_ENVS_DIRS" \
    "$HF_HOME" \
    "$TORCH_HOME" \
    "$PIP_CACHE_DIR" \
    "$XDG_CACHE_HOME" \
    "$CONDA_PKGS_DIRS" \
    "$TMPDIR" \
    "$PARTEDIT_ROOT/logs"

# Keep datasets/real_bench_pairs -> real so Track 02 and Track 03 share one dataset copy
if [[ ! -e "$PARTEDIT_DATA/real_bench_pairs" ]]; then
    ln -s real "$PARTEDIT_DATA/real_bench_pairs"
fi

# Auto-link pre-cached local models if available (zero disk copy, zero download)
PRECACHE_DIR="${PRECACHE_MODELS_DIR:-}"
if [[ -z "$PRECACHE_DIR" && -d /root/eb-public/huggingface-models ]]; then
    PRECACHE_DIR="/root/eb-public/huggingface-models"
fi
if [[ -n "$PRECACHE_DIR" && -d "$PRECACHE_DIR/black-forest-labs" ]]; then
    for m in FLUX.1-dev FLUX.1-Kontext-dev FLUX.2-dev; do
        src="$PRECACHE_DIR/black-forest-labs/$m"
        dst="$PARTEDIT_MODELS/black-forest-labs/$m"
        if [[ -d "$src" && ! -e "$dst" ]]; then
            ln -s "$src" "$dst"
            echo "[setup] Linked pre-cached model: $m -> $src"
        fi
    done
fi

echo "============================================================"
echo "Part-Edit Workspace Ready"
echo "  PARTEDIT_ROOT : $PARTEDIT_ROOT"
echo "  Datasets      : $PARTEDIT_DATA"
echo "  Models        : $PARTEDIT_MODELS"
echo "  Outputs       : $PARTEDIT_ROOT/outputs"
echo "  Envs / Cache  : $CONDA_ENVS_DIRS | $PARTEDIT_ROOT/cache"
echo "  Detected GPUs : $(partedit_detect_ngpu)"
echo "============================================================"
df -h "$PARTEDIT_ROOT"
