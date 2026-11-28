#!/usr/bin/env bash
# Figures 4-9, the results section. Intermediate tables are rebuilt first, then
# each figure script reads them from figures_out/.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run figures/fig04_two_regimes.py

run figures/prepare_lead_scan.py
run figures/fig05_cost_vs_lead.py

run figures/prepare_crps.py
run figures/fig06_crps.py

run figures/fig07_reduction.py
run figures/fig08_cost_vs_capacity.py

run figures/prepare_ab_scan.py
run figures/fig09_alpha_beta.py
