#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PART_EDIT_HOST_PYTHON:-python3}" "$PROJECT_DIR/scripts/launch.py" "$@"
