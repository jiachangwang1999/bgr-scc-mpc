#!/usr/bin/env bash
# MPC experiments.
#
# A configuration whose data/mpc_results_<suffix>/summary.csv already exists is
# skipped, so the script can be restarted after an interruption. Select a subset
# with GROUPS, e.g. GROUPS=paper bash run/04_mpc.sh
#
#   paper    the published configuration, S_s_max = 200 mm, H = 10
#   h        horizon scan, H = 1 ... 10            -> mpc_results_h<H>
#   ss       capacity scan, 100 ... 180 mm         -> mpc_results_ss<SS>
#   ab       alpha-beta scan, 16 combinations      -> mpc_results_ab_a<A>b<B>
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

GROUPS="${GROUPS:-paper,h,ss,ab}"
has() { [[ ",$GROUPS," == *",$1,"* ]]; }
tag() { echo "$1" | sed 's/\.//g'; }
todo() { [[ ! -f "$MPC_DATA_DIR/mpc_results_$1/summary.csv" ]]; }

if has paper; then
    if todo paper; then
        run mpc/run_mpc.py
    else
        echo "== skip paper (already done)"
    fi
fi

if has h; then
    for H in 1 2 3 4 5 6 7 8 9 10; do
        if todo "h$H"; then
            run mpc/run_mpc.py --lead "$((H + 1))" --out "h$H"
        else
            echo "== skip h$H (already done)"
        fi
    done
fi

if has ss; then
    for SS in 100 120 140 160 180; do
        if todo "ss$SS"; then
            run mpc/run_mpc.py --ss "$SS" --out "ss$SS"
        else
            echo "== skip ss$SS (already done)"
        fi
    done
fi

if has ab; then
    # One row of the grid holds beta = 1, the other alpha = 1; the corner
    # (alpha = beta = 1) is the paper run above.
    for A in 1.5 2 2.5 3 3.5 4 4.5 5; do
        t="ab_a$(tag "$A")b1"
        if todo "$t"; then
            run mpc/run_mpc.py --alpha "$A" --irrmult 1 --out "$t"
        else
            echo "== skip $t (already done)"
        fi
    done
    for B in 1.5 2 2.5 3 3.5 4 4.5 5; do
        t="ab_a1b$(tag "$B")"
        if todo "$t"; then
            run mpc/run_mpc.py --alpha 1 --irrmult "$B" --out "$t"
        else
            echo "== skip $t (already done)"
        fi
    done
fi
