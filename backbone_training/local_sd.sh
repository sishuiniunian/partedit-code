#!/usr/bin/env bash
# Use the local server's existing assets when present. No downloads on lab-59.
set -euo pipefail
cd "$(dirname "$0")"
export PROFILE=local
base=$HOME/archive/zhouzy
if [[ -d $HOME/partedit_probe/models/stable-diffusion-v1-5 && -d $HOME/partedit_probe/models/diffusers && -z ${MODELS:-} ]];then
  export MODELS=$HOME/partedit_probe/models LOCAL_MODELS=1
fi
if [[ -f $HOME/partedit_lab59_resources/datasets/blender/manifests/train.jsonl ]];then
  export BLENDER="${BLENDER:-$HOME/partedit_lab59_resources/datasets/blender}"
fi
real=$base/Part_Edit_file/collect_photo_seg/real_bench_pairs
if [[ -f $real/human_coarse_manifest.jsonl ]];then export REAL="${REAL:-$real}";fi
if [[ -x $base/miniconda3/envs/flux-fill/bin/python && -x $base/miniconda3/envs/qwen-image-edit/bin/python ]];then
  export SDPY="${SDPY:-$base/miniconda3/envs/flux-fill/bin/python}"
  export QPY="${QPY:-$base/miniconda3/envs/qwen-image-edit/bin/python}"
fi
if [[ ${PLAN_ONLY:-0} != 1 && -z ${CUDA_VISIBLE_DEVICES:-} ]];then
  echo "Choose idle devices first, e.g. CUDA_VISIBLE_DEVICES=6,7 bash local_sd.sh" >&2; exit 2
fi
exec bash launch.sh "$@"
