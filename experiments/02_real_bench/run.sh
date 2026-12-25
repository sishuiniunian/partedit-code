#!/usr/bin/env bash
# One-click entrypoint for Track 02 (Real-186 cross-epoch evaluation & spatial anti-bleed configs)
# Just activate your Python env and run ONE command:
#   PARTEDIT_ROOT=/root/data bash experiments/02_real_bench/run.sh [inventory|dry-run|eval] [args...]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
source "$REPO_ROOT/env.sh"
cd "$REPO_ROOT"

export NGPU="${NGPU:-$(partedit_detect_ngpu)}"
action="${1:-inventory}"
if (( $# )); then shift; fi
echo "[02_real_bench] action=$action root=$PARTEDIT_ROOT ngpu=$NGPU real_dir=$PARTEDIT_DATA/real_bench_pairs"

case "$action" in
    inventory)
        bash "$REPO_ROOT/scripts/bootstrap.sh" none 0
        exec python -m partedit.real_bench --resources "$PART_EDIT_RESOURCES" --inventory "$@"
        ;;
    dry-run)
        bash "$REPO_ROOT/scripts/bootstrap.sh" real 0
        exec python -m partedit.real_bench --resources "$PART_EDIT_RESOURCES" --dry-run "$@"
        ;;
    eval)
        bash "$REPO_ROOT/scripts/bootstrap.sh" real 0
        exec python -m partedit.real_bench --resources "$PART_EDIT_RESOURCES" --ngpu "$NGPU" "$@"
        ;;
    *)
        bash "$REPO_ROOT/scripts/bootstrap.sh" real 0
        exec python -m partedit.real_bench --resources "$PART_EDIT_RESOURCES" "$action" "$@"
        ;;
esac
