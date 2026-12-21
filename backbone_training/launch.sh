#!/usr/bin/env bash
# Run each selected model's preflight before allocating hours of full training.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${PARTEDIT_CONTAINER:-} != 1 ]]; then
  exec bash docker.sh "${PROFILE:-remote}" start "$@"
fi
source ./profile.sh
select_jobs "$@"
for job in "${jobs[@]}";do
  if [[ -e "$ROOT/${TAG:-default}/full/$job/complete" ]];then echo "Already complete: $job"; continue;fi
  bash run.sh smoke "$job"
  bash run.sh full "$job"
done
