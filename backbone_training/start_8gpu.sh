#!/usr/bin/env bash
# Standalone job entry. The working directory should be on persistent storage.
set -euo pipefail
release=9ef5fad55ee4d176b3a05eefcf4ea01c58446d15
if [[ ${1:-} == --resume ]]; then
  shift
  export PARTEDIT_RESUME=1
fi
if [[ -n ${1:-} ]]; then
  export PARTEDIT_ROOT="$1"
elif [[ -z ${PARTEDIT_ROOT:-} ]]; then
  if [[ -d "$PWD/native/full/q21" ]]; then
    export PARTEDIT_ROOT="$PWD"
  elif [[ -d "$PWD/partedit_8gpu/native/full/q21" ]]; then
    export PARTEDIT_ROOT="$PWD/partedit_8gpu"
  elif [[ -d "$HOME/partedit_base_runs/native/full/q21" ]]; then
    export PARTEDIT_ROOT="$HOME/partedit_base_runs"
  else
    export PARTEDIT_ROOT="$PWD/partedit_8gpu"
  fi
fi
if [[ ${PARTEDIT_RESUME:-0} == 1 ]]; then
  if [[ ! -e "$PARTEDIT_ROOT/native/full/q21/complete_b966" && ! -s "$PARTEDIT_ROOT/native/full/q21/latest.pt" ]]; then
    echo "Missing first Qwen 2.1 run under $PARTEDIT_ROOT. Refusing to start it from scratch." >&2
    exit 2
  fi
fi
mkdir -p "$PARTEDIT_ROOT"
PARTEDIT_ROOT=$(cd "$PARTEDIT_ROOT" && pwd -P)
exec 7>"$PARTEDIT_ROOT/bootstrap.lock"
flock -n 7 || { echo "Another eight-GPU launcher owns $PARTEDIT_ROOT"; exit 1; }
code="$PARTEDIT_ROOT/code-$release"
if [[ ! -d "$code/.git" ]]; then
  echo "Downloading Part-Edit $release"
  tmp=$(mktemp -d "$PARTEDIT_ROOT/.checkout.XXXXXXXX")
  git clone --single-branch --branch backbone-training --no-checkout https://github.com/sishuiniunian/partedit-code.git "$tmp"
  git -C "$tmp" checkout --detach "$release"
  mv -T "$tmp" "$code"
fi
[[ $(git -C "$code" rev-parse HEAD) == "$release" ]] || { echo 'Unexpected code revision'; exit 1; }
exec bash "$code/backbone_training/direct.sh"
