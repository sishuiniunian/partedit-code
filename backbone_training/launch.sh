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
for job in "${jobs[@]}";do
  QUEUE_INDEX=$((QUEUE_INDEX+1))
  export QUEUE_NEXT="${jobs[$QUEUE_INDEX]:-end}"
  echo "$(date -Is) QUEUE $QUEUE_INDEX/$QUEUE_TOTAL job=$job next=$QUEUE_NEXT"
  if [[ -e "$ROOT/${TAG:-default}/full/$job/complete_b966" ]];then echo "Already complete: $job"; continue;fi
  bash run.sh smoke "$job"
  bash run.sh full "$job"
done
