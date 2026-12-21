#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PROFILE=remote PARTEDIT_CONTAINER=1 NPROC=8 GLOBAL_BATCH=8 SIDE=native TAG=native
export CAP_GIB=21 EPOCHS=5 STEPS=30 LORA_RANK=32 LR=0.0001 SEED=42 SAVE_EVERY=200
export ROOT="${PARTEDIT_ROOT:-/resources/partedit}"
[[ "$ROOT" == /* ]] || { echo 'PARTEDIT_ROOT must be absolute' >&2; exit 2; }
export DATA="$ROOT/data" MODELS="$ROOT/models" HF_HOME="$ROOT/hf"
export HOME="$ROOT/home"
if [[ ${1:-} == plan ]]; then exec bash container.sh plan; fi
mkdir -p "$HOME" "$ROOT/logs" "$HF_HOME"
[[ -w "$ROOT" ]] || { echo "Persistent storage not writable: $ROOT" >&2; exit 1; }
if [[ -z ${HF_TOKEN:-} ]];then echo 'HF_TOKEN not set. Gated model downloads require access.' >&2;fi
exec bash container.sh launch
