#!/usr/bin/env bash
# Daily rainfall observations: download GSOD for the eight stations, then merge
# the yearly files into one series per city at $MPC_DATA_DIR/gsod_merged/.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run data_prep/download_gsod.py
run data_prep/merge_gsod.py
