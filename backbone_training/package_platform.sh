#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive HEAD requirements.txt vendor/DiffSynth-Studio/{diffsynth,LICENSE} | tar -x -C "$tmp"
mkdir "$tmp/backbone_training"
cp backbone_training/{*.py,*.sh,blender150.txt} "$tmp/backbone_training/"
cp backbone_training/Dockerfile.platform "$tmp/Dockerfile"
(cd "$tmp/backbone_training" && bash platform.sh plan && bash test_docker.sh)
tar czf "${1:-$HOME/partedit-8gpu.tar.gz}" -C "$tmp" .
