#!/usr/bin/env bash
# One-click idempotent bootstrap invoked automatically by every experiments/*/run.sh.
# After activating your Python environment, running any experiment script will:
#   1. Initialize $PARTEDIT_ROOT directories & symlink local pre-cached models
#   2. Verify/download ZiYu1510/partedit datasets & metric weights if missing
#   3. Run a fast multi-GPU NCCL preflight when running on >1 GPU (unless SKIP_NCCL_CHECK=1)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$REPO_ROOT/env.sh"

NEED_DATA="${1:-all}"       # none | metrics | real | blender | all
RUN_NCCL="${2:-0}"          # 0 | 1

# Step 1: Ensure workspace skeleton + pre-cached model symlinks (instant if already ready)
bash "$REPO_ROOT/scripts/setup_workspace.sh" "$PARTEDIT_ROOT" >/dev/null

# Step 2: Auto-download & verify missing datasets/metrics (instant skip if already verified)
if [[ "$NEED_DATA" != "none" ]]; then
    need_dl=0
    case "$NEED_DATA" in
        all)
            [[ ! -f "$PARTEDIT_DATA/blender/.resource_receipt.json" ]] && need_dl=1
            [[ ! -f "$PARTEDIT_DATA/real/.resource_receipt.json" ]] && need_dl=1
            [[ ! -f "$PARTEDIT_MODELS/metrics/lpips_alex_lin.pth" ]] && need_dl=1
            ;;
        blender)
            [[ ! -f "$PARTEDIT_DATA/blender/.resource_receipt.json" ]] && need_dl=1
            ;;
        real)
            [[ ! -f "$PARTEDIT_DATA/real/.resource_receipt.json" ]] && need_dl=1
            ;;
        metrics)
            [[ ! -f "$PARTEDIT_MODELS/metrics/lpips_alex_lin.pth" ]] && need_dl=1
            ;;
    esac
    if [[ "$need_dl" == "1" ]]; then
        echo "[bootstrap] Missing verified dataset ($NEED_DATA) under $PARTEDIT_ROOT; auto-downloading..."
        python "$REPO_ROOT/scripts/download_data.py" --root "$PARTEDIT_ROOT" --only "$NEED_DATA"
    fi
fi

# Step 3: Optional fast NCCL preflight check on multi-GPU launches
if [[ "$RUN_NCCL" == "1" && "${SKIP_NCCL_CHECK:-0}" != "1" ]]; then
    local_ngpu="${NPROC:-${NGPU:-$(partedit_detect_ngpu)}}"
    if (( local_ngpu > 1 )); then
        echo "[bootstrap] Running multi-GPU NCCL preflight (nproc=$local_ngpu)..."
        python -m torch.distributed.run --standalone --nproc_per_node="$local_ngpu" "$REPO_ROOT/scripts/check_nccl.py" --quick
    fi
fi
