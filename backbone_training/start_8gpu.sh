#!/usr/bin/env bash
# Standalone job entry. The working directory should be on persistent storage.
set -euo pipefail
release=b238a7c2482a37fb57831d9242592b9533486ba1
export PARTEDIT_ROOT="${1:-${PARTEDIT_ROOT:-$PWD/partedit_8gpu}}"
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
