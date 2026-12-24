#!/usr/bin/env bash
# Test the exact argv delivered to Docker, with no daemon, GPU, token or dataset.
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export HOME=$scratch PATH="$scratch:$PATH" HF_TOKEN=placeholder_for_test
unset SIDE TAG ROOT GPUS PROFILE NPROC GLOBAL_BATCH MODELS BLENDER REAL IMAGE CONTAINER_NAME PLAN_ONLY PARTEDIT_CONTAINER
cat > "$scratch/docker" <<'DOCKER'
#!/usr/bin/env bash
printf '%s\n' "$@"
for key in "$@"; do case "$key" in SIDE|TAG) echo "$key=${!key}" ;; esac; done
DOCKER
chmod +x "$scratch/docker"
expect() { grep -Fxq -- "$1" "$scratch/args" || { echo "Missing: $1" >&2; exit 1; }; }
reject() { if "$@" >/dev/null 2>&1; then echo "Unexpected success: $*" >&2; exit 1; fi; }
for script in *.sh; do bash -n "$script"; done
for profile in local remote; do
  bash docker.sh "$profile" build > "$scratch/args"
  expect build; expect "$profile"; expect "partedit-backbones:$profile"; expect backbone_training/Dockerfile
  plan=$(PROFILE=$profile bash container.sh plan)
  [[ $plan == "$(bash docker.sh "$profile" plan)" ]]
  bash docker.sh "$profile" prepare > "$scratch/args"
  expect prepare; expect NVIDIA_VISIBLE_DEVICES=void
  bash docker.sh "$profile" status > "$scratch/args"
  expect status
done
bash docker.sh remote start > "$scratch/args"
for arg in SIDE=native TAG=native --gpus all NPROC=8 --init -d --name launch q2511 q2511_swatch q21 q21_swatch kontext HF_TOKEN; do expect "$arg"; done
! grep -q 'placeholder_for_test\|sd15\|sdxl\|flux2' "$scratch/args" || exit 1
GPUS=2,3,4 NPROC=3 GLOBAL_BATCH=3 bash docker.sh remote smoke q21_swatch > "$scratch/args"
for arg in '"device=2,3,4"' GLOBAL_BATCH=3 NPROC=3 SIDE=native TAG=native; do expect "$arg"; done
SIDE=512 TAG=default bash docker.sh remote smoke q21 > "$scratch/args"
expect SIDE=512; expect TAG=default
mkdir -p "$HOME/partedit_probe/models/"{stable-diffusion-v1-5,diffusers} "$HOME/fake data" "$HOME/real"
BLENDER="$HOME/fake data" REAL="$HOME/real" CUDA_VISIBLE_DEVICES=2,4 bash local_sd.sh > "$scratch/args"
for arg in '"device=2,4"' NPROC=2 launch sd15 sdxl LOCAL_MODELS=1 "$HOME/fake data:/inputs/blender:ro" \
    "$HOME/real:/inputs/real:ro" "$HOME/partedit_probe/models:$HOME/partedit_probe/models:ro" \
    "$HOME/partedit_sd_runs:/resources"; do expect "$arg"; done
! grep -q 'CUDA_VISIBLE_DEVICES\|q2511\|kontext' "$scratch/args" || exit 1
GPUS=7 NPROC=1 bash docker.sh local smoke sdxl > "$scratch/args"
expect '"device=7"'; expect smoke; expect sdxl
reject bash docker.sh local start
reject env GPUS=2,2 bash docker.sh local start
reject env GPUS=2,4,5 bash docker.sh local check
reject bash docker.sh remote start sd15
reject bash docker.sh remote prepare flux2
reject env PROFILE=local bash container.sh prepare q21
reject env PROFILE=remote bash container.sh smoke sdxl
echo 'PASS Docker CLI, profiles, mounts, GPU selection and job validation'

# Exercise the real shell queue with stubbed Python/NVIDIA calls.
cat > "$scratch/python" <<'PYTHON'
#!/usr/bin/env bash
echo "$*" >> "$HOME/calls"
PYTHON
printf '#!/usr/bin/env bash\nexit 0\n' > "$scratch/nvidia-smi"
chmod +x "$scratch/python" "$scratch/nvidia-smi"
export PARTEDIT_CONTAINER=1 ROOT="$scratch/resources" HF_HOME="$scratch/hf" PROFILE=remote
unset LOCAL_MODELS TAG SIDE
bash container.sh prepare q2511 q2511_swatch q21 > /dev/null
[[ $(grep -cx 'data.py q2511' "$HOME/calls") == 1 ]]
grep -qx 'data.py q21' "$HOME/calls"
bash container.sh launch q21 > /dev/null
grep -q 'nproc_per_node=8 check_gpu.py' "$HOME/calls"
[[ $(grep -c 'worker.py q21 train' "$HOME/calls") == 2 ]]
for mode in smoke full; do
  test -s "$ROOT/native/$mode/q21/complete"
  grep -q "evaluate.py real $ROOT/native/$mode/q21/real" "$HOME/calls"
done
bash container.sh launch q21 > /dev/null
[[ $(grep -c 'worker.py q21 train' "$HOME/calls") == 2 ]]
PROFILE=local LOCAL_MODELS=1 bash container.sh smoke sd15 > /dev/null
grep -q 'nproc_per_node=2 worker.py sd15 train' "$HOME/calls"
! grep -q 'data.py sd15' "$HOME/calls" || exit 1
echo 'PASS simulated prepare, smoke, full, evaluation and completion markers'
