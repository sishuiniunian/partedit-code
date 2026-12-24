#!/usr/bin/env bash
# Standalone job entry. The working directory should be on persistent storage.
set -euo pipefail
release=fe676fceb98077fd7f189f28cf43951ac2ee5102
if [[ ${1:-} == --resume ]]; then
  shift
  export PARTEDIT_RESUME=1
fi
export PARTEDIT_ROOT="${1:-${PARTEDIT_ROOT:-$PWD/partedit_8gpu}}"
if [[ ${PARTEDIT_RESUME:-0} == 1 ]];then
  if [[ ! -e "$PARTEDIT_ROOT/native/full/q21/complete_b966" && ! -s "$PARTEDIT_ROOT/native/full/q21/latest.pt" ]];then
    echo "Missing first Qwen 2.1 run. Refusing to start it from scratch." >&2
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
