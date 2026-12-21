#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export HOME="$scratch" PATH="$scratch:$PATH" HF_TOKEN=dummy PARTEDIT_ROOT="$scratch/results"
unset PARTEDIT_CONTAINER PARTEDIT_DATA PARTEDIT_MODELS PARTEDIT_HF
cat > "$scratch/python" <<'PY'
#!/usr/bin/env bash
[[ "$HOME" == "$TEST_HOME" && -z ${HF_TOKEN:-} ]] || exit 71
case "$*" in *'pip install'*|*'venv'*) exit 72;;esac
echo "$*" >> "$HOME/calls"
PY
export TEST_HOME=$HOME
printf '#!/bin/bash\nexit 0\n' > "$scratch/nvidia-smi"
chmod +x "$scratch/python" "$scratch/nvidia-smi"
mkdir -p "$PARTEDIT_ROOT/native/full/q21"
touch "$PARTEDIT_ROOT/native/full/q21/complete"
bash direct.sh > "$scratch/out"
[[ $(awk '/^.* QUEUE [0-9]/{print $4}' "$scratch/out" | xargs) == 'job=q21 job=q21_swatch job=q2511 job=q2511_swatch job=kontext' ]]
[[ $(grep -c 'nproc_per_node=8 worker.py .* train' "$HOME/calls") == 10 ]]
[[ $(grep -c 'evaluate.py ' "$HOME/calls") == 20 ]]
[[ $(grep -c 'evaluate.py b966 .*full/' "$HOME/calls") == 5 ]]
[[ $(grep -c 'evaluate.py b150 .*smoke/' "$HOME/calls") == 5 ]]
bash direct.sh > "$scratch/resume"
[[ $(grep -c 'Already complete' "$scratch/resume") == 5 ]]
echo 'PASS direct active environment, five jobs, full Blender and real, smoke/full and restart'
