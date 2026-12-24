#!/usr/bin/env bash
# Host CLI. Run from any directory. All Python code runs in the image.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
  echo 'Usage: bash docker.sh remote|local build|plan|check|prepare|smoke|start|status|logs|stop [jobs...]' >&2
  exit 2
}
(( $# >= 2 )) || usage
export PROFILE=$1
action=$2
shift 2
source ./profile.sh
image="${IMAGE:-partedit-backbones:$PROFILE}"
name="${CONTAINER_NAME:-partedit-backbones-$PROFILE}"
case "$action" in
  logs) exec docker logs --tail 100 -f "$name" ;;
  stop) exec docker stop -t 60 "$name" ;;
  plan) PLAN_ONLY=1 select_jobs "$@" ;;
  build)
    mkdir -p "$ROOT/logs"
    cd ..
    docker build --target "$PROFILE" -f backbone_training/Dockerfile -t "$image" . \
      2>&1 | tee -a "$ROOT/logs/build-$PROFILE.log"
    exit ;;
  prepare|smoke|check|start|status) select_jobs "$@" ;;
  *) usage ;;
esac
mkdir -p "$ROOT/logs"
args=(run --rm --init --user "$(id -u):$(id -g)" -e USER=partedit -e HOME=/tmp/partedit
      --shm-size 32g -v "$(realpath "$ROOT"):/resources" -e "NPROC=$NPROC" -e "GLOBAL_BATCH=$GLOBAL_BATCH")
if [[ $action == status ]]; then
  exec docker "${args[@]}" -e NVIDIA_VISIBLE_DEVICES=void "$image" status
fi
for key in HF_TOKEN HF_ENDPOINT HF_HUB_DISABLE_XET TAG LOAD_PARALLEL ACT_OFFLOAD ADAPTIVE_ACT ACT_TARGET_GIB CAP_GIB SHAPE_BATCH SIDE \
           LR SEED EPOCHS STEPS LORA_RANK SAVE_EVERY EVAL_WORKERS NCCL_P2P_DISABLE NCCL_IB_DISABLE; do
  if [[ -n ${!key:-} ]]; then args+=(-e "$key"); fi
done

# Existing native caches include the absolute model directory in config.json.
# Bind it read-only at the same path. New machines download under /resources.
if [[ $PROFILE == local ]]; then
  models=$HOME/partedit_probe/models
  blender=$HOME/partedit_lab59_resources/datasets/blender
  real=$HOME/archive/zhouzy/Part_Edit_file/collect_photo_seg/real_bench_pairs
  if [[ -d $models/stable-diffusion-v1-5 && -d $models/diffusers ]]; then MODELS=${MODELS:-$models}; fi
  if [[ -f $blender/manifests/train.jsonl ]]; then BLENDER=${BLENDER:-$blender}; fi
  if [[ -f $real/human_coarse_manifest.jsonl ]]; then REAL=${REAL:-$real}; fi
  if [[ -z ${LOAD_PARALLEL:-} ]]; then args+=(-e LOAD_PARALLEL=2); fi
fi
for key in MODELS BLENDER REAL; do
  path=${!key:-}
  [[ -n $path ]] || continue
  [[ -d $path && $path == /* ]] || { echo "Expected an existing absolute directory: $key=$path" >&2; exit 2; }
  case "$key" in
    MODELS) target=$path; args+=(-e LOCAL_MODELS=1) ;;
    BLENDER) target=/inputs/blender ;;
    REAL) target=/inputs/real ;;
  esac
  args+=(-v "$(realpath "$path"):$target:ro" -e "$key=$target")
done
if [[ $action == prepare ]]; then
  args+=(-e NVIDIA_VISIBLE_DEVICES=void)
else
  gpus=${GPUS:-}
  if [[ -z $gpus && $PROFILE == remote ]]; then gpus=all; fi
  if [[ $gpus == all && $PROFILE == remote ]]; then
    args+=(--gpus all)
  elif [[ $gpus =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    IFS=, read -ra cards <<< "$gpus"
    if (( ${#cards[@]} != NPROC )) || [[ $(printf '%s\n' "${cards[@]}" | sort -nu | wc -l) != "$NPROC" ]]; then
      echo "Select exactly $NPROC distinct GPUs" >&2; exit 2
    fi
    args+=(--gpus "\"device=$gpus\"")
  else
    echo 'Set GPUS to idle physical indices, e.g. GPUS=2,4' >&2; exit 2
  fi
fi
if [[ $action == start ]]; then
  args+=(-d --name "$name")
  action=launch
fi
exec docker "${args[@]}" "$image" "$action" "${jobs[@]}"
