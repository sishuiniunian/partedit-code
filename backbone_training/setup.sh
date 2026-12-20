#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROOT="${ROOT:-$HOME/partedit_base_runs}"
mkdir -p "$ROOT/logs"
exec > >(tee -a "$ROOT/logs/install.log") 2>&1
for env in env sd;do
  python3.11 -m venv "$ROOT/$env"
  py="$ROOT/$env/bin/python"
  "$py" -m pip install -U pip
  "$py" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  "$py" -m pip install pillow scipy scikit-image sentencepiece protobuf safetensors accelerate huggingface_hub
  if [[ "$env" == env ]];then
    "$py" -m pip install transformers==5.12.1 peft==0.19.1 bitsandbytes==0.48.2 \
      'git+https://github.com/modelscope/DiffSynth-Studio.git@e5a44c42776978457b61d51d595a1f6746c3d87a'
    "$py" -c 'import bitsandbytes, diffsynth.pipelines.qwen_image_21'
  else
    "$py" -m pip install transformers==4.57.3 diffusers==0.36.0
    "$py" -c 'from diffusers import UNet2DConditionModel'
  fi
  "$py" -m pip freeze > "$ROOT/logs/$env.freeze"
done
