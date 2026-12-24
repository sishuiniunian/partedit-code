#!/usr/bin/env bash
# Run each selected model's preflight before allocating hours of full training.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${PARTEDIT_CONTAINER:-} != 1 && ${PARTEDIT_DIRECT:-} != 1 ]]; then
  exec bash docker.sh "${PROFILE:-remote}" start "$@"
fi
source ./profile.sh
select_jobs "$@"
export QUEUE_TOTAL="${#jobs[@]}" QUEUE_INDEX=0
declare -A ready=()
export DATA_CHECKED=0 ASYNC_EVAL=0
if [[ ${PARTEDIT_DIRECT:-0} == 1 ]];then export ASYNC_EVAL=1;fi
pending=
prefetch=
finish_eval(){
  if [[ -n $pending ]];then
    local pid=$pending
    pending=
    wait "$pid" || { echo "Evaluation failed. See $previous/logs/eval.log"; return 1; }
  fi
}
cleanup(){
  if [[ -n $prefetch ]];then kill "$prefetch" 2>/dev/null || true; wait "$prefetch" 2>/dev/null || true;fi
  finish_eval
}
trap cleanup EXIT
for job in "${jobs[@]}";do
  QUEUE_INDEX=$((QUEUE_INDEX+1))
  export QUEUE_NEXT="${jobs[$QUEUE_INDEX]:-end}"
  echo "$(date -Is) QUEUE $QUEUE_INDEX/$QUEUE_TOTAL job=$job next=$QUEUE_NEXT"
  if [[ -e "$ROOT/${TAG:-default}/full/$job/complete_b966" ]];then echo "Already complete: $job"; continue;fi
  base="$ROOT/${TAG:-default}"
  full="$base/full/$job"
  if [[ $ASYNC_EVAL == 1 && -s "$full/predictions_ready" ]];then
    echo "Resume CPU evaluation only: $job"
    finish_eval
    bash eval_full.sh "$full" "$job" &
    pending=$!;previous=$full
    continue
  fi
  key=${job%%_*}
  export WEIGHTS_CHECKED=${ready[$key]:-0}
  if [[ -s "$base/smoke/$job/complete" || -s "$base/full/$job/config.json" || -s "$base/full/$job/latest.pt" ]];then
    echo "Skipping prior smoke: $job"
  else
    bash run.sh smoke "$job"
    export DATA_CHECKED=1 WEIGHTS_CHECKED=1
  fi
  # Overlap the next backbone download with current GPU work.
  nextkey=${QUEUE_NEXT%%_*}
  if [[ $ASYNC_EVAL == 1 && $QUEUE_NEXT != end && $nextkey != "$key" && ! -e "$base/full/$QUEUE_NEXT/complete_b966" ]];then
    echo "Prefetch $QUEUE_NEXT during $job"
    python data.py "$QUEUE_NEXT" >>"$ROOT/logs/prefetch.log" 2>&1 &
    prefetch=$!
  fi
  bash run.sh full "$job"
  export DATA_CHECKED=1
  ready[$key]=1
  if [[ $ASYNC_EVAL == 1 ]];then
    finish_eval
    bash eval_full.sh "$full" "$job" &
    pending=$!;previous=$full
  fi
  if [[ -n $prefetch ]];then
    if wait "$prefetch";then ready[$nextkey]=1;else echo "Prefetch failed. Retrying at $QUEUE_NEXT startup.";fi
    prefetch=
  fi
done
finish_eval
trap - EXIT
