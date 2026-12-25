#!/usr/bin/env bash
# Run in the operator's active Python environment. No install or environment creation.
set -euo pipefail
export PARTEDIT_ROOT="${PARTEDIT_ROOT:-$PWD/partedit_8gpu}"
cd "$(dirname "$0")"
[[ "$PARTEDIT_ROOT" == /* ]] || { echo 'Use an absolute PARTEDIT_ROOT'; exit 2; }
_DETECTED_GPU=$(if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then echo "$CUDA_VISIBLE_DEVICES" | awk -F, "{print NF}"; else nvidia-smi -L 2>/dev/null | grep -c "^GPU " || true; fi)
[[ "${_DETECTED_GPU:-0}" =~ ^[1-9][0-9]*$ ]] || _DETECTED_GPU=8
export PROFILE=remote PARTEDIT_DIRECT=1 NPROC="${NPROC:-$_DETECTED_GPU}" GLOBAL_BATCH="${GLOBAL_BATCH:-8}" SIDE="${SIDE:-native}" TAG="${TAG:-native}"
export CAP_GIB=21 EPOCHS=5 STEPS=30 LORA_RANK=32 LR=0.0001 SEED=42 SAVE_EVERY=50
export ROOT="$PARTEDIT_ROOT" DATA="${PARTEDIT_DATA:-$PARTEDIT_ROOT/data}"
export MODELS="${PARTEDIT_MODELS:-$PARTEDIT_ROOT/models}" HF_HOME="${PARTEDIT_HF:-$PARTEDIT_ROOT/hf}"
export PYTHONPATH="$(realpath ../vendor/DiffSynth-Studio)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" HF_HUB_DOWNLOAD_TIMEOUT=180
unset LOCAL_MODELS HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [[ ${1:-} == plan ]]; then exec bash container.sh plan; fi
for tool in flock nvidia-smi python; do command -v "$tool"; done
for dir in "$ROOT/logs" "$DATA" "$MODELS" "$HF_HOME"; do
  [[ $dir == /* ]] || { echo "Use absolute paths: $dir"; exit 2; }
  mkdir -p "$dir"
  [[ -w $dir ]] || { echo "Cannot write $dir"; exit 1; }
done
exec 8>"$ROOT/direct.lock"
flock -n 8 || { echo "Queue active in $ROOT"; exit 1; }
exec > >(tee -a "$ROOT/logs/startup.log") 2>&1
if [[ ${PARTEDIT_RESUME:-0} == 1 ]];then python resume_report.py;fi
df -h "$ROOT" "$DATA" "$MODELS" "$HF_HOME"
python - <<'PY'
import sys,shutil,os
print('Interpreter',sys.executable,sys.version)
if sys.version_info < (3,11):raise SystemExit('Python 3.11+ required')
import torch,bitsandbytes,evaluate
from diffsynth.pipelines import qwen_image,qwen_image_21,flux_image
print('Torch',torch.__version__,'CUDA',torch.version.cuda,'bitsandbytes',bitsandbytes.__version__)
if shutil.disk_usage(os.environ['ROOT']).free<700*2**30:
    print('WARNING: less than 700 GiB free for training caches and outputs. Monitor free space.')
PY
exec bash container.sh launch
