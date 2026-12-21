#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./profile.sh
export MODELS="${MODELS:-$ROOT/models}" DATA="${DATA:-$ROOT/data}" HF_HOME="${HF_HOME:-$ROOT/hf}"
action=${1:-launch}
if (( $# )); then shift; fi
case "$action" in
  plan) PLAN_ONLY=1 select_jobs "$@" ;;
  status) exec python status.py ;;
  bash|python) exec "$action" "$@" ;;
  prepare|check|smoke|launch) select_jobs "$@" ;;
  *) echo 'Expected plan, status, check, prepare, smoke, launch, bash or python' >&2; exit 2 ;;
esac

if [[ ${PARTEDIT_CONTAINER:-} != 1 && ${PARTEDIT_DIRECT:-} != 1 ]]; then
  echo 'Use bash docker.sh on the host' >&2
  exit 2
fi
mkdir -p "$ROOT/logs" "$HF_HOME"
exec > >(tee -a "$ROOT/logs/container.log") 2>&1
echo "$(date -Is) action=$action profile=$PROFILE jobs=${jobs[*]} nproc=$NPROC devices=${NVIDIA_VISIBLE_DEVICES:-all} tag=${TAG:-default}"
df -h "$ROOT" /dev/shm
python -m pip freeze > "$ROOT/logs/$PROFILE.freeze"
if [[ $action == prepare ]]; then
  exec 9>"$ROOT/queue.lock"
  flock -n 9 || { echo 'another queue owns ROOT'; exit 1; }
  python data.py
  if [[ ${LOCAL_MODELS:-0} != 1 ]]; then
    declare -A fetched=()
    for job in "${jobs[@]}"; do
      key=${job%%_*}
      if [[ -z ${fetched[$key]:-} ]]; then
        python data.py "$key"
        fetched[$key]=1
      fi
    done
  fi
  echo "$(date -Is) prepare completed"
  exit 0
fi
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.free,memory.total --format=csv
python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" check_gpu.py
case "$action" in
  check) exit 0 ;;
  smoke) exec bash run.sh smoke "${jobs[@]}" ;;
  launch) exec bash launch.sh "${jobs[@]}" ;;
esac
