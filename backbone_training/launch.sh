#!/usr/bin/env bash
# Run each selected model's preflight before allocating hours of full training.
set -euo pipefail
cd "$(dirname "$0")"
export ROOT="${ROOT:-$HOME/partedit_base_runs}"
if [[ ! -x "${QPY:-$ROOT/env/bin/python}" || ! -x "${SDPY:-$ROOT/sd/bin/python}" ]];then bash setup.sh;fi
if (( ! $# ));then set -- q2511 q2511_swatch sdxl kontext sd15 q21 q21_swatch flux2 flux2_swatch;fi
for job in "$@";do
  if [[ -e "$ROOT/${TAG:-default}/full/$job/complete" ]];then echo "Already complete: $job"; continue;fi
  bash run.sh smoke "$job"
  bash run.sh full "$job"
done
