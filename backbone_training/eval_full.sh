#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run=$1 job=$2
export LIMIT=0 EVAL_WORKERS="${EVAL_WORKERS:-6}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset SMOKE_GEOMETRY
exec > >(tee -a "$run/logs/eval.log" "$ROOT/logs/queue.log") 2>&1
echo "$(date -Is) CPU evaluation start $job"
for split in b966 real; do
  python evaluate.py "$split" "$run/$split"
done
flock "$ROOT/summary.lock" python summary.py
echo "$(date -Is) DONE $job" | tee "$run/complete"
cp "$run/complete" "$run/complete_b966"
