#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PARTEDIT_ROOT="${PARTEDIT_ROOT:-$HOME/partedit_8gpu}"
[[ "$PARTEDIT_ROOT" == /* ]] || exit 2
export PYTHONPATH="$(realpath ../vendor/DiffSynth-Studio)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
if [[ ${1:-} == plan ]]; then exec bash platform.sh plan; fi
for tool in flock nvidia-smi python3; do command -v "$tool"; done
python3 -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)], "Use Python 3.11 or 3.12"'
mkdir -p "$PARTEDIT_ROOT/logs"
exec 8>"$PARTEDIT_ROOT/direct.lock"
flock -n 8 || { echo 'Already running'; exit 1; }
exec > >(tee -a "$PARTEDIT_ROOT/logs/startup.log") 2>&1
envdir="$PARTEDIT_ROOT/venv-$(python3 -c 'import sys; print(sys.version_info.minor)')"
if [[ ! -x "$envdir/bin/python" ]];then python3 -m venv "$envdir";fi
export PATH="$envdir/bin:$PATH"
fingerprint=$(sha256sum ../requirements.txt direct.sh | sha256sum | cut -d' ' -f1)
if [[ ! -e "$envdir/.ready-$fingerprint" ]];then
  python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 -r ../requirements.txt bitsandbytes==0.48.2
  python -c 'import evaluate, bitsandbytes; from diffsynth.pipelines import qwen_image, qwen_image_21, flux_image'
  touch "$envdir/.ready-$fingerprint"
fi
exec bash platform.sh
