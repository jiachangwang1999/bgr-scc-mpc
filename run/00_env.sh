#!/usr/bin/env bash
# Shared settings for the stage scripts. Source it, do not run it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export MPC_DATA_DIR="${MPC_DATA_DIR:-$ROOT/data}"
export PYTHON="${PYTHON:-python}"

mkdir -p "$MPC_DATA_DIR"

run() {
    echo
    echo "== $*"
    "$PYTHON" "$@"
}
