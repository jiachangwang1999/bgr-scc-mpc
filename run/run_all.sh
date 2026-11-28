#!/usr/bin/env bash
# Run the whole chain from raw downloads to figures.
#
# The MPC stage is by far the longest: 32 configurations x 8 cities x 5 arms.
# Run it in the background and watch data/mpc_results_*/summary.csv appear.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

for stage in 01_observations 02_forecasts 03_scc 04_mpc 05_figures; do
    echo
    echo "########## $stage ##########"
    bash "$HERE/$stage.sh"
done

echo
echo "done. results in $MPC_DATA_DIR, figures in $ROOT/figures_out"
