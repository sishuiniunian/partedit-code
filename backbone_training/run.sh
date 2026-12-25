#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${PARTEDIT_CONTAINER:-} != 1 && ${PARTEDIT_DIRECT:-} != 1 ]]; then
  action=${1:-smoke}
  if (( $# )); then shift; fi
  case "$action" in
    full) action=start ;;
    smoke) ;;
    *) echo 'Expected smoke or full' >&2; exit 2 ;;
  esac
  exec bash docker.sh "${PROFILE:-remote}" "$action" "$@"
fi
source ./profile.sh
export DATA="${DATA:-$ROOT/data}" MODELS="${MODELS:-$ROOT/models}" HF_HOME="${HF_HOME:-$ROOT/hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DIFFSYNTH_SKIP_DOWNLOAD=True
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
mode=${1:-smoke}
case "$mode" in
  smoke) if [[ $SIDE == native ]];then export SMOKE_GEOMETRY=1;fi
         export LIMIT="${LIMIT:-$NPROC}" TRAIN_LIMIT="${TRAIN_LIMIT:-$((GLOBAL_BATCH*2))}" STEPS="${STEPS:-2}" EPOCHS="${EPOCHS:-1}" SAVE_EVERY="${SAVE_EVERY:-1}" ;;
  full) export LIMIT=0 TRAIN_LIMIT=0 STEPS="${STEPS:-30}" EPOCHS="${EPOCHS:-5}" ;;
  *) echo "Usage: bash run.sh smoke|full [q2511 ...]"; exit 2 ;;
esac
if (( $# ));then shift;fi
select_jobs "$@"
mkdir -p "$ROOT/logs"
exec 9>"$ROOT/queue.lock"
flock -w 60 9 || { echo 'another queue owns ROOT';exit 1; }
exec > >(tee -a "$ROOT/logs/queue.log" 9>&-) 2>&1
stamp(){ echo "$(date -Is) $*"; }
export RUN_SESSION="$(date +%s)-$$-$RANDOM"
phase(){
  current=$1
  python monitor.py "$ROOT" "$current" "${job:-setup}" "$mode" "${2:-}"
}
failed(){
  trap - ERR
  stamp "FAILED job=${job:-setup} stage=${current:-setup} line=$1 exit=$2"
  phase failed "stage=${current:-setup} line=$1 exit=$2" || true
  exit "$2"
}
trap 'failed "$LINENO" "$?"' ERR
job=${jobs[0]}
phase preflight

stamp "START profile=$PROFILE mode=$mode jobs=$* GPUs=${NVIDIA_VISIBLE_DEVICES:-all} total_processes=$NPROC SIDE=$SIDE"
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv
df -h "$ROOT"
python monitor.py "$ROOT" 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; flock -u 9' EXIT
python -c "import torch; assert torch.cuda.device_count()>=$NPROC, 'not enough visible devices'"
phase dataset
if [[ ${DATA_CHECKED:-0} != 1 ]];then python data.py;fi
export QUEUE_TOTAL="${QUEUE_TOTAL:-${#jobs[@]}}"
job_index=${QUEUE_INDEX:-1}
job_index=$((job_index-1))
for job in "${jobs[@]}";do
  export RUN="$ROOT/${TAG:-default}/$mode/$job"
  mkdir -p "$RUN/logs"
  job_index=$((job_index+1))
  export QUEUE_INDEX=$job_index
  if (( ${#jobs[@]} > 1 ));then export QUEUE_NEXT="${jobs[$job_index]:-end}";fi
  stamp "JOB $job $RUN index=$job_index/$QUEUE_TOTAL next=${QUEUE_NEXT:-end} session=$RUN_SESSION"
  phase weights
  if [[ ${LOCAL_MODELS:-0} != 1 && ${WEIGHTS_CHECKED:-0} != 1 ]];then python data.py "$job";fi
  for stage in encode train;do
    slots=${LOAD_PARALLEL:-}
    if [[ -z $slots ]];then
      if [[ $PROFILE == remote ]];then slots=$(LOAD_JOB="$job" LOAD_STAGE="$stage" python runtime.py);else slots=2;fi
    fi
    phase "$stage" "load_parallel=$slots"
    stamp "$job $stage load_parallel=$slots cap_GiB=${CAP_GIB:-21} adaptive=${ADAPTIVE_ACT:-1} activation_target_GiB=${ACT_TARGET_GIB:-auto}"
    LOAD_PARALLEL="$slots" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" worker.py "$job" "$stage" 2>&1 | tee -a "$RUN/logs/$stage.log"
  done
  if [[ ${STOP_AFTER_STEPS:-0} -gt 0 ]];then
    python performance.py
    stamp "STOPPED_EARLY $job at STOP_AFTER_STEPS=$STOP_AFTER_STEPS"
    continue
  fi
  if [[ $mode == full && ${ASYNC_EVAL:-0} == 1 ]];then
    python performance.py
    stamp "Predictions ready $job" > "$RUN/predictions_ready"
    continue
  fi
  blender=b150
  if [[ $mode == full ]];then blender=b966;fi
  for split in "$blender" real;do
    phase "eval_$split"
    stamp "$job eval $split"
    python evaluate.py "$split" "$RUN/$split" 2>&1 | tee -a "$RUN/logs/eval.log"
  done
  phase summarize
  python performance.py
  flock "$ROOT/summary.lock" python summary.py
  stamp "DONE $job" | tee "$RUN/complete"
  if [[ $mode == full ]];then cp "$RUN/complete" "$RUN/complete_b966";fi
done
phase finished
stamp 'FINISHED all requested jobs'
