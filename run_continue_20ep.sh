#!/usr/bin/env bash
set -euo pipefail

R=${PART_EDIT_RESOURCES:-${PARTEDIT_ROOT:-$PWD/workspace}}
SUITE=${SUITE:-main_5ep}
EXPS=${EXPS:-"exp08_sca_v2 exp07_sca_v1 exp04_color_token exp06_vae_swatch exp05_controlnet"}
TARGET_EPOCHS=${TARGET_EPOCHS:-20}
EVAL_EPOCHS=${EVAL_EPOCHS:-"0 4 9 14 19"}
_DET_G=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU " || true); [[ "${_DET_G:-0}" =~ ^[1-9][0-9]*$ ]] || _DET_G=8; NGPU=${NGPU:-$_DET_G}
LIMIT=${LIMIT:-}

export PART_EDIT_RESOURCES="$R"
export SUITE NGPU LIMIT
export EPOCHS="$TARGET_EPOCHS"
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

ckpt_path_for() {
  local ed="$1" exp="$2" ep="$3"
  if [[ "$exp" == "exp02_text_lora" ]]; then
    echo "$ed/lora/epoch-${ep}"
  else
    echo "$ed/lora/epoch-${ep}.safetensors"
  fi
}

read -r -a EXP_LIST <<< "$(echo "$EXPS" | tr ',' ' ')"
read -r -a EP_LIST <<< "$(echo "$EVAL_EPOCHS" | tr ',' ' ')"
EVAL_EPOCHS_CSV=$(IFS=,; echo "${EP_LIST[*]}")
EXPS_CLEAN="${EXP_LIST[*]}"
TOTAL=${#EXP_LIST[@]}

refresh_summaries() {
  python -m partedit.evaluate --summarize-suite --resources "$R" --suite "$SUITE" >/dev/null || true
  python -m partedit.evaluate --summarize-multiepoch \
    --exps "$EXPS_CLEAN" --eval-epochs "$EVAL_EPOCHS_CSV" \
    --resources "$R" --suite "$SUITE" || true
}

log_msg "suite" "===== CONTINUE suite=$SUITE target_epochs=$TARGET_EPOCHS eval_epochs=[$EVAL_EPOCHS_CSV] ngpu=$NGPU limit=${LIMIT:-full} resources=$R ====="
log_msg "suite" "===== PRIORITY ORDER ($TOTAL exps): $EXPS_CLEAN ====="

# 0. Backfill expanded summary.csv/summary.md/summary.json for existing results immediately
refresh_summaries

# 1. Verify dataset/models/caches (instant SKIP if already present)
python -m partedit.prepare --all --resources "$R" --suite-dir "$OUT"
python -m partedit.prepare --cache base --resources "$R" --num-shards "$NGPU" --suite-dir "$OUT"

ANY_FAILED=0
DONE_LIST=""
SUITE_T0=$(date +%s)

run_one_exp() {
  local idx="$1" exp="$2"
  local ed="$OUT/$exp"
  local expected_n="${LIMIT:-966}"
  mkdir -p "$ed"/{ckpt,lora,preds,metrics,logs}

  # Sidecar caches (instant SKIP if already built)
  for sc in $(sidecars_for "$exp"); do
    log_msg "suite" "===== [$idx/$TOTAL] $exp : CACHE ($sc) check =====" "$exp" "cache:$sc"
    python -m partedit.prepare --cache "$sc" --resources "$R" --num-shards "$NGPU" --suite-dir "$OUT"
  done

  # 1. Continue training from ckpt/latest up to TARGET_EPOCHS
  local train_done="$ed/train_${TARGET_EPOCHS}ep.done"
  if [[ ! -f "$train_done" ]]; then
    log_msg "suite" "===== [$idx/$TOTAL] $exp : CONTINUE TRAIN -> ${TARGET_EPOCHS}ep start =====" "$exp" "train"
    if [[ "$exp" == "exp02_text_lora" ]]; then
      python -m torch.distributed.run --nproc_per_node="$NGPU" --standalone -m partedit.train_text \
        --exp "$exp" --epochs "$TARGET_EPOCHS" --resources "$R" --suite "$SUITE"
    else
      accelerate launch --num_processes "$NGPU" --mixed_precision bf16 -m partedit.train \
        --exp "$exp" --epochs "$TARGET_EPOCHS" --resources "$R" --suite "$SUITE"
    fi
    for ep in "${EP_LIST[@]}"; do
      local cp; cp=$(ckpt_path_for "$ed" "$exp" "$ep")
      if [[ ! -e "$cp" ]]; then
        echo "Missing expected checkpoint after training: $cp" >&2
        return 1
      fi
    done
    date -Iseconds > "$train_done"
    rm -f "$ed/FAILED"
    log_msg "suite" "===== [$idx/$TOTAL] $exp : CONTINUE TRAIN -> ${TARGET_EPOCHS}ep done =====" "$exp" "train"
  else
    log_msg "suite" "SKIP [$idx/$TOTAL] $exp : TRAIN (${train_done##*/} exists)" "$exp" "train"
  fi

  # 2. Multi-epoch sharded inference & evaluation (e.g. epoch 0, 4, 9, 14, 19)
  for ep in "${EP_LIST[@]}"; do
    local tag="ep${ep}"
    local eval_dir="$ed/eval_${tag}"
    local ckpt_path; ckpt_path=$(ckpt_path_for "$ed" "$exp" "$ep")
    mkdir -p "$eval_dir"

    if [[ -f "$eval_dir/eval.done" ]]; then
      log_msg "suite" "SKIP [$idx/$TOTAL] $exp ($tag) : already evaluated" "$exp" "eval:$tag"
      continue
    fi

    # Reuse existing epoch-4 (5ep) predictions & metrics from main_5ep without re-running inference
    if [[ "$ep" -eq 4 && -f "$ed/metrics/summary.json" && -d "$ed/preds" ]]; then
      local n_prev; n_prev=$(find -L "$ed/preds" -maxdepth 1 -name '*.png' ! -name '.*' | wc -l)
      if [[ "$n_prev" -ge "$expected_n" ]]; then
        ln -sfn ../preds "$eval_dir/preds"
        ln -sfn ../metrics "$eval_dir/metrics"
        date -Iseconds > "$eval_dir/infer.done"
        date -Iseconds > "$eval_dir/eval.done"
        log_msg "suite" "REUSE [$idx/$TOTAL] $exp ($tag) : linked existing ${n_prev}/${expected_n} preds & metrics" "$exp" "eval:$tag"
        refresh_summaries
        continue
      fi
    fi

    if [[ ! -e "$ckpt_path" ]]; then
      echo "Checkpoint missing for $exp $tag: $ckpt_path" >&2
      return 1
    fi

    # Sharded Inference
    if [[ ! -f "$eval_dir/infer.done" ]]; then
      mkdir -p "$eval_dir/preds"
      log_msg "suite" "===== [$idx/$TOTAL] $exp ($tag) : INFER start (${NGPU} shards, ckpt=${ckpt_path##*/}) =====" "$exp" "infer:$tag"
      local pids=()
      for ((i = 0; i < NGPU; i++)); do
        CUDA_VISIBLE_DEVICES="$i" python -m partedit.infer \
          --exp "$exp" --shard "$i/$NGPU" --ckpt "$ckpt_path" --eval-tag "$tag" \
          --resources "$R" --suite "$SUITE" &
        pids+=("$!")
      done
      local t_inf; t_inf=$(date +%s)
      while :; do
        local alive=0
        for pid in "${pids[@]}"; do
          kill -0 "$pid" 2>/dev/null && alive=1
        done
        [[ "$alive" -eq 0 ]] && break
        sleep 60 &
        wait "$!" 2>/dev/null || true
        local n_done; n_done=$(find -L "$eval_dir/preds" -maxdepth 1 -name '*.png' ! -name '.*' | wc -l)
        local dt=$(( $(date +%s) - t_inf ))
        log_msg "$exp | infer:$tag" "ALL SHARDS progress: ${n_done}/${expected_n} images (${dt}s elapsed)" "$exp" "infer:$tag"
      done
      local rc=0
      for pid in "${pids[@]}"; do
        wait "$pid" || rc=1
      done
      [[ "$rc" -ne 0 ]] && return "$rc"
      local final_n; final_n=$(find -L "$eval_dir/preds" -maxdepth 1 -name '*.png' ! -name '.*' | wc -l)
      if [[ "$final_n" -lt "$expected_n" ]]; then
        echo "Expected $expected_n predictions for $exp $tag, found $final_n" >&2
        return 1
      fi
      date -Iseconds > "$eval_dir/infer.done"
      log_msg "suite" "===== [$idx/$TOTAL] $exp ($tag) : INFER done (${final_n}/${expected_n}) =====" "$exp" "infer:$tag"
    else
      log_msg "suite" "SKIP [$idx/$TOTAL] $exp ($tag) : INFER (infer.done exists)" "$exp" "infer:$tag"
    fi

    # Evaluation
    log_msg "suite" "===== [$idx/$TOTAL] $exp ($tag) : EVAL start =====" "$exp" "eval:$tag"
    python -m partedit.evaluate --exp "$exp" --eval-tag "$tag" --resources "$R" --suite "$SUITE"
    date -Iseconds > "$eval_dir/eval.done"
    log_msg "suite" "===== [$idx/$TOTAL] $exp ($tag) : EVAL done =====" "$exp" "eval:$tag"
    refresh_summaries
  done

  date -Iseconds > "$ed/eval_${TARGET_EPOCHS}ep.done"
}

IDX=0
for exp in "${EXP_LIST[@]}"; do
  IDX=$((IDX + 1))
  if [[ -f "$OUT/$exp/eval_${TARGET_EPOCHS}ep.done" ]]; then
    log_msg "suite" "SKIP [$IDX/$TOTAL] $exp (eval_${TARGET_EPOCHS}ep.done already exists)" "$exp" "done"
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
    log_msg "suite" "COMPLETED [$IDX/$TOTAL] $exp | done:${DONE_LIST} | elapsed=${ELAPSED}s" "$exp" "done"
  fi
  refresh_summaries
done

log_msg "suite" "===== CONTINUE SUITE FINISHED (failed=$ANY_FAILED) =====" "" "finished"
refresh_summaries
exit "$ANY_FAILED"
