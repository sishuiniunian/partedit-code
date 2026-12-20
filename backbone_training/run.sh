#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROOT="${ROOT:-$HOME/partedit_base_runs}"
export DATA="${DATA:-$ROOT/data}" MODELS="${MODELS:-$ROOT/models}" HF_HOME="${HF_HOME:-$ROOT/hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DIFFSYNTH_SKIP_DOWNLOAD=True
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NPROC="${NPROC:-8}"
export GLOBAL_BATCH="${GLOBAL_BATCH:-8}"
export QPY="${QPY:-$ROOT/env/bin/python}" SDPY="${SDPY:-$ROOT/sd/bin/python}"
mode=${1:-smoke}
case "$mode" in
  smoke) export LIMIT="$NPROC" TRAIN_LIMIT="$((GLOBAL_BATCH*2))" STEPS=2 EPOCHS=1 SAVE_EVERY=1 ;;
  full) export LIMIT=0 TRAIN_LIMIT=0 STEPS="${STEPS:-30}" EPOCHS="${EPOCHS:-5}" ;;
  *) echo "Usage: bash run.sh smoke|full [q2511 ...]"; exit 2 ;;
esac
if (( $# ));then shift;fi
if (( ! $# ));then set -- q2511 q2511_swatch sdxl kontext sd15 q21 q21_swatch flux2 flux2_swatch;fi
mkdir -p "$ROOT/logs"
exec 9>"$ROOT/queue.lock"
flock -n 9 || { echo 'another queue owns ROOT';exit 1; }
exec > >(tee -a "$ROOT/logs/queue.log") 2>&1
stamp(){ echo "$(date -Is) $*"; }
trap 'stamp "FAILED job=${job:-setup} line=$LINENO exit=$?"' ERR
stamp "START mode=$mode jobs=$* GPUs=${CUDA_VISIBLE_DEVICES:-all} total_processes=$NPROC"
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv
df -h "$ROOT"
"$QPY" monitor.py "$ROOT" 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$QPY" -c "import torch; assert torch.cuda.device_count()>=$NPROC, 'not enough visible devices'"
"$QPY" data.py
for job in "$@";do
  [[ "$job" =~ ^(q21|q2511|flux2)(_swatch)?$|^(kontext|sd15|sdxl)$ ]] || exit 2
  py="$QPY"; if [[ $job == sd* ]];then py="$SDPY";fi
  export RUN="$ROOT/${TAG:-default}/$mode/$job"
  mkdir -p "$RUN/logs"
  stamp "JOB $job $RUN"
  if [[ ${LOCAL_MODELS:-0} != 1 ]];then "$QPY" data.py "$job";fi
  for stage in encode train;do
    stamp "$job $stage"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" worker.py "$job" "$stage" 2>&1 | tee -a "$RUN/logs/$stage.log"
  done
  for split in b150 real;do
    stamp "$job eval $split"
    "$QPY" evaluate.py "$split" "$RUN/$split" 2>&1 | tee -a "$RUN/logs/eval.log"
  done
  "$QPY" summary.py
  stamp "DONE $job" | tee "$RUN/complete"
done
stamp 'FINISHED all requested jobs'
