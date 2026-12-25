# Sourced before downloads. The cluster and local queues never overlap.
export PROFILE="${PROFILE:-remote}"
case "$PROFILE" in
  remote)
    defaults=(q21 q21_swatch q2511 q2511_swatch kontext)
    _DEF_GPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU " || true); [[ "${_DEF_GPU:-0}" =~ ^[1-9][0-9]*$ ]] || _DEF_GPU=8
    export ROOT="${ROOT:-${PARTEDIT_ROOT:-$HOME/partedit_base_runs}}" NPROC="${NPROC:-$_DEF_GPU}"
    ;;
  local)
    defaults=(sd15 sdxl)
    export ROOT="${ROOT:-$HOME/partedit_sd_runs}" NPROC="${NPROC:-2}"
    ;;
  *) echo "Unknown PROFILE=$PROFILE" >&2; exit 2 ;;
esac
export SIDE="${SIDE:-native}"
if [[ $SIDE == native ]]; then export TAG="${TAG:-native}"; fi
export GLOBAL_BATCH="${GLOBAL_BATCH:-8}"
if [[ ! $NPROC =~ ^[1-9][0-9]*$ || ! $GLOBAL_BATCH =~ ^[1-9][0-9]*$ ]] || ((GLOBAL_BATCH%NPROC)); then
  echo "GLOBAL_BATCH=$GLOBAL_BATCH must be divisible by NPROC=$NPROC" >&2; exit 2
fi
select_jobs(){
  jobs=("$@")
  if (( ! $# ));then jobs=("${defaults[@]}");fi
  for job in "${jobs[@]}";do
    valid=0
    for allowed in "${defaults[@]}";do if [[ "$job" == "$allowed" ]];then valid=1;fi;done
    if (( ! valid ));then echo "$PROFILE rejects '$job'. Allowed jobs: ${defaults[*]}" >&2;exit 2;fi
  done
  if [[ ${PLAN_ONLY:-0} == 1 ]];then
    echo "profile=$PROFILE nproc=$NPROC batch=$GLOBAL_BATCH root=$ROOT jobs=${jobs[*]}"
    exit 0
  fi
}
