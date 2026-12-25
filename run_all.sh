#!/usr/bin/env bash
set -euo pipefail

R=${PART_EDIT_RESOURCES:-${PARTEDIT_ROOT:-$PWD/workspace}}
EXPS=${EXPS:-"exp07_sca_v1 exp08_sca_v2 exp01_rgb_precolor exp04_color_token exp06_vae_swatch exp03_paint_anything exp05_controlnet exp02_text_lora"}
SUITE=${SUITE:-main_5ep}
_DET_G=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU " || true); [[ "${_DET_G:-0}" =~ ^[1-9][0-9]*$ ]] || _DET_G=8; NGPU=${NGPU:-$_DET_G}
LIMIT=${LIMIT:-}
EPOCHS=${EPOCHS:-}

export PART_EDIT_RESOURCES="$R"
export SUITE NGPU LIMIT EPOCHS
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}

OUT="$R/outputs/$SUITE"
mkdir -p "$OUT"

log_msg() {
  python -m partedit.log --stage "$1" --msg "$2" --suite-dir "$OUT" ${3:+--exp "$3"} ${4:+--phase "$4"}
}

sidecars_for() {
  case "$1" in
    exp08_sca_v2)         echo "shading" ;;
    exp01_rgb_precolor)   echo "precolor" ;;
    exp06_vae_swatch)     echo "swatch" ;;
    exp05_controlnet)     echo "ctrl" ;;
    exp03_paint_anything) echo "pa_prompt pa_anchors" ;;
    *)                    echo "" ;;
  esac
}

log_msg "suite" "===== START suite=$SUITE ngpu=$NGPU limit=${LIMIT:-full} epochs=${EPOCHS:-5} resources=$R ====="

# 1. Download, verify, and unpack dataset / models / LPIPS weights
python -m partedit.prepare --all --resources "$R" --suite-dir "$OUT"

# 2. Build shared keep_source base cache (8-GPU parallel)
python -m partedit.prepare --cache base --resources "$R" --num-shards "$NGPU" --suite-dir "$OUT"

read -r -a EXP_LIST <<< "$EXPS"
TOTAL=${#EXP_LIST[@]}
ANY_FAILED=0
DONE_LIST=""
SUITE_T0=$(date +%s)

run_one_exp() {
  local idx="$1" exp="$2"
  local ed="$OUT/$exp"
  mkdir -p "$ed"/{ckpt,lora,preds,metrics,logs}

  # Sidecar caches required by this method
  for sc in $(sidecars_for "$exp"); do
    log_msg "suite" "===== [$idx/$TOTAL] $exp : CACHE ($sc) start =====" "$exp" "cache:$sc"
    python -m partedit.prepare --cache "$sc" --resources "$R" --num-shards "$NGPU" --suite-dir "$OUT"
  done

  # Training
  if [[ ! -f "$ed/train.done" ]]; then
    log_msg "suite" "===== [$idx/$TOTAL] $exp : TRAIN start =====" "$exp" "train"
    if [[ "$exp" == "exp02_text_lora" ]]; then
      python -m torch.distributed.run --nproc_per_node="$NGPU" --standalone -m partedit.train_text \
        --exp "$exp" --resources "$R" --suite "$SUITE"
    else
      accelerate launch --num_processes "$NGPU" --mixed_precision bf16 -m partedit.train \
        --exp "$exp" --resources "$R" --suite "$SUITE"
    fi
    date -Iseconds > "$ed/train.done"
    rm -f "$ed/FAILED"
    log_msg "suite" "===== [$idx/$TOTAL] $exp : TRAIN done =====" "$exp" "train"
  else
    log_msg "suite" "SKIP [$idx/$TOTAL] $exp : TRAIN (train.done exists)" "$exp" "train"
  fi

  # Sharded Inference
  if [[ ! -f "$ed/infer.done" ]]; then
    log_msg "suite" "===== [$idx/$TOTAL] $exp : INFER start (${NGPU} shards) =====" "$exp" "infer"
    local expected_n="${LIMIT:-966}"
    local pids=()
    for ((i = 0; i < NGPU; i++)); do
      CUDA_VISIBLE_DEVICES="$i" python -m partedit.infer \
        --exp "$exp" --shard "$i/$NGPU" --resources "$R" --suite "$SUITE" &
      pids+=("$!")
    done
    # Periodic 60s aggregate progress monitor across all shards
    local t_inf; t_inf=$(date +%s)
    while :; do
      local alive=0
      for pid in "${pids[@]}"; do
        kill -0 "$pid" 2>/dev/null && alive=1
      done
      [[ "$alive" -eq 0 ]] && break
      sleep 60 &
      wait "$!" 2>/dev/null || true
      local n_done; n_done=$(find "$ed/preds" -maxdepth 1 -name '*.png' ! -name '.*' | wc -l)
      local dt=$(( $(date +%s) - t_inf ))
      log_msg "$exp | infer" "ALL SHARDS progress: ${n_done}/${expected_n} images (${dt}s elapsed)" "$exp" "infer"
    done
    local rc=0
    for pid in "${pids[@]}"; do
      wait "$pid" || rc=1
    done
    [[ "$rc" -ne 0 ]] && return "$rc"
    local final_n; final_n=$(find "$ed/preds" -maxdepth 1 -name '*.png' ! -name '.*' | wc -l)
    if [[ "$final_n" -lt "$expected_n" ]]; then
      echo "Expected $expected_n predictions, found $final_n" >&2
      return 1
    fi
    date -Iseconds > "$ed/infer.done"
    log_msg "suite" "===== [$idx/$TOTAL] $exp : INFER done (${final_n}/${expected_n}) =====" "$exp" "infer"
  else
    log_msg "suite" "SKIP [$idx/$TOTAL] $exp : INFER (infer.done exists)" "$exp" "infer"
  fi

  # Evaluation
  if [[ ! -f "$ed/eval.done" ]]; then
    log_msg "suite" "===== [$idx/$TOTAL] $exp : EVAL start =====" "$exp" "eval"
    python -m partedit.evaluate --exp "$exp" --resources "$R" --suite "$SUITE"
    date -Iseconds > "$ed/eval.done"
    log_msg "suite" "===== [$idx/$TOTAL] $exp : EVAL done =====" "$exp" "eval"
  fi
}

IDX=0
for exp in "${EXP_LIST[@]}"; do
  IDX=$((IDX + 1))
  if [[ -f "$OUT/$exp/eval.done" ]]; then
    log_msg "suite" "SKIP [$IDX/$TOTAL] $exp (eval.done already exists)" "$exp" "done"
    DONE_LIST="$DONE_LIST $exp"
    continue
  fi
  set +e
  ( set -euo pipefail; run_one_exp "$IDX" "$exp" )
  RC=$?
  set -e
  if [[ "$RC" -ne 0 ]]; then
    ANY_FAILED=1
    ERR_LOG=$(ls -t "$OUT/$exp/logs/"*error*.log "$OUT/$exp/logs/"*.log 2>/dev/null | head -n 1 || true)
    {
      echo "exit_code=$RC"
      echo "failed_at=$(date -Iseconds)"
      [[ -n "$ERR_LOG" ]] && { echo "--- tail $ERR_LOG ---"; tail -n 80 "$ERR_LOG"; }
    } > "$OUT/$exp/FAILED"
    log_msg "suite" "ERROR [$IDX/$TOTAL] $exp FAILED (exit=$RC); recorded $OUT/$exp/FAILED, continuing next exp" "$exp" "failed"
  else
    DONE_LIST="$DONE_LIST $exp"
    ELAPSED=$(( $(date +%s) - SUITE_T0 ))
    log_msg "suite" "COMPLETED [$IDX/$TOTAL] $exp | done:${DONE_LIST} | suite elapsed=${ELAPSED}s" "$exp" "done"
  fi
  python -m partedit.evaluate --summarize-suite --resources "$R" --suite "$SUITE" || true
done

log_msg "suite" "===== SUITE FINISHED (failed=$ANY_FAILED) =====" "" "finished"
python -m partedit.evaluate --summarize-suite --resources "$R" --suite "$SUITE"
exit "$ANY_FAILED"
