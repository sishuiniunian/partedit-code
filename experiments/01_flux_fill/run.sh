#!/usr/bin/env bash
# One-click entrypoint for Track 01 (FLUX.1-Fill-dev 8-exp comparison & 20-ep continuation)
# Just activate your Python env and run ONE command:
#   PARTEDIT_ROOT=/root/data bash experiments/01_flux_fill/run.sh [check|prepare|smoke|run|continue]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
source "$REPO_ROOT/env.sh"
cd "$REPO_ROOT"

export NGPU="${NGPU:-$(partedit_detect_ngpu)}"
export GLOBAL_BATCH="${GLOBAL_BATCH:-8}"
if (( GLOBAL_BATCH % NGPU != 0 )); then
    echo "ERROR: GLOBAL_BATCH=$GLOBAL_BATCH must be divisible by NGPU=$NGPU" >&2
    exit 2
fi
export GRAD_ACCUM="${GRAD_ACCUM:-$(( GLOBAL_BATCH / NGPU ))}"
export SUITE="${SUITE:-01_flux_fill/main_5ep}"

action="${1:-run}"
if (( $# )); then shift; fi
echo "[01_flux_fill] action=$action root=$PARTEDIT_ROOT ngpu=$NGPU global_batch=$GLOBAL_BATCH grad_accum=$GRAD_ACCUM suite=$SUITE"

case "$action" in
    check)
        bash "$REPO_ROOT/scripts/bootstrap.sh" none 0
        exec python -m partedit.prepare --check --resources "$PART_EDIT_RESOURCES"
        ;;
    prepare)
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 0
        exec python -m partedit.prepare --all --resources "$PART_EDIT_RESOURCES" "$@"
        ;;
    smoke)
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 1
        export LIMIT="${LIMIT:-32}" EPOCHS="${EPOCHS:-1}" SUITE="${SUITE:-01_flux_fill/smoke}"
        exec bash run_all.sh "$@"
        ;;
    run)
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 1
        exec bash run_all.sh "$@"
        ;;
    continue)
        bash "$REPO_ROOT/scripts/bootstrap.sh" all 1
        exec bash run_continue_20ep.sh "$@"
        ;;
    *)
        echo "Usage: bash experiments/01_flux_fill/run.sh [check|prepare|smoke|run|continue]"
        exit 2
        ;;
esac
