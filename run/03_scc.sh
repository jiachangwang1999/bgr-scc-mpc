#!/usr/bin/env bash
# Seasonally coherent calibration.
#
#   run_step1.py        transform fit and monthly observation climatology
#   run_step2.py        shared forecast transform and per-lead SCC parameters
#   scc_calibrate.py    calibrated 50-member ensemble (S3) and 500-draw mean (S2)
#   run_step3b_s2mean.py  conditional mean with the larger sample used by MPC
#   eval_crps.py        CRPS by city and lead time
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run scc/run_step1.py
run scc/run_step2.py
run scc/scc_calibrate.py
run scc/run_step3b_s2mean.py
run scc/eval_crps.py
