# -*- coding: utf-8 -*-
"""Run the MPC experiments with run-time overrides of ``mpc_config``.

The production code is never edited: this driver changes the ``mpc_config``
module object *before* ``mpc_optimizer`` and ``run_experiments`` are imported,
then puts it back into ``sys.modules`` so that every downstream import sees the
patched values.

Order matters.  ``mpc_optimizer`` builds its state grid at import time from
``S_S_MAX``, and ``run_experiments`` captures ``LEAD_DAYS``, ``EXPERIMENTS`` and
``OUT_DIR`` at import time.  Patching after those imports silently does nothing,
so the driver asserts that the values actually propagated.

Defaults are the paper settings (see ``mpc_config``), so a scan only needs the
argument that changes:

    python mpc/run_mpc.py                                  # 8 cities, 5 arms
    python mpc/run_mpc.py --alpha 3 --irrmult 1 --out ab_a3b1
    python mpc/run_mpc.py --ss 160 --out ss160
    python mpc/run_mpc.py --lead 7 --out h6
    python mpc/run_mpc.py --cities Guangzhou --dry          # config check only
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ap = argparse.ArgumentParser()
ap.add_argument("--alpha", type=float, default=None,
                help="overflow penalty multiplier (alpha). Default: mpc_config")
ap.add_argument("--irrmult", type=float, default=None,
                help="external irrigation price multiplier; beta = irrmult x P_max")
ap.add_argument("--ss", type=float, default=None, help="storage capacity S_s_max (mm)")
ap.add_argument("--g", type=float, default=None, help="maximum supply G_max (mm/d)")
ap.add_argument("--wmax", type=float, default=None, help="maximum daily release W_max (mm/d)")
ap.add_argument("--dg", type=float, default=None, help="supply grid step (mm)")
ap.add_argument("--dw", type=float, default=None, help="release grid step (mm)")
ap.add_argument("--lead", type=int, default=None,
                help="LEAD_DAYS of the receding horizon; the paper uses 11, i.e. H = 10")
ap.add_argument("--s0gfrac", type=float, default=None,
                help="constant supply of the NO CONTROL arm, as a fraction of G_max")
ap.add_argument("--a_price", type=float, default=None, help="amplitude A of the seasonal price")
ap.add_argument("--b_price", type=float, default=None, help="base price B; P_max = A + B")
ap.add_argument("--tv", default=None,
                choices=["min_price", "none", "ramp", "ramp_sale"],
                help="terminal water value of the dynamic program")
ap.add_argument("--tvprice", type=float, default=None,
                help="constant terminal price, only with --tv min_price")
ap.add_argument("--tvtop", type=float, default=None,
                help="left end of the terminal ramp, only with --tv ramp")
ap.add_argument("--arms", default=None, help="comma separated experiment arms")
ap.add_argument("--cities", default=None, help="comma separated cities")
ap.add_argument("--out", default=None, help="output sub-directory suffix")
ap.add_argument("--dry", action="store_true", help="print the config check and exit")
a = ap.parse_args()

import mpc_config as CFG                                     # noqa: E402

if a.alpha is not None:
    CFG.ALPHA = float(a.alpha)
if a.ss is not None:
    CFG.S_S_MAX = float(a.ss)
if a.g is not None:
    CFG.G_MAX = float(a.g)
if a.lead is not None:
    if int(a.lead) < 2:
        raise SystemExit("--lead must be >= 2")
    CFG.LEAD_DAYS = int(a.lead)
if a.irrmult is not None:
    if float(a.irrmult) < 0:
        raise SystemExit("--irrmult must be >= 0")
    CFG.P_IRR_MULT = float(a.irrmult)
if a.s0gfrac is not None:
    if float(a.s0gfrac) < 0:
        raise SystemExit("--s0gfrac must be >= 0")
    CFG.S0_G_FRAC = float(a.s0gfrac)
if a.a_price is not None:
    if float(a.a_price) < 0:
        raise SystemExit("--a_price must be >= 0 (0 gives a constant price)")
    CFG.A_PRICE = float(a.a_price)
if a.b_price is not None:
    if float(a.b_price) <= 0:
        raise SystemExit("--b_price must be > 0")
    CFG.B_PRICE = float(a.b_price)
if a.dg is not None:
    if float(a.dg) <= 0:
        raise SystemExit("--dg must be > 0")
    CFG.DELTA_G = float(a.dg)
if a.dw is not None:
    if float(a.dw) <= 0:
        raise SystemExit("--dw must be > 0")
    CFG.DELTA_W = float(a.dw)
if a.wmax is not None:
    if float(a.wmax) <= 0:
        raise SystemExit("--wmax must be > 0")
    CFG.W_MAX = float(a.wmax)

# The derived prices are computed once, at import time, in mpc_config; recompute
# them here, and push the same values into BGR_PARAMS, which bgr_step and the DP
# share.
CFG.P_MAX = CFG.A_PRICE + CFG.B_PRICE
CFG.P_IRR = CFG.P_IRR_MULT * CFG.P_MAX
CFG.O_PENALTY = CFG.ALPHA * CFG.P_MAX
CFG.S0_G_RATE = CFG.G_MAX * CFG.S0_G_FRAC
CFG.BGR_PARAMS.update({
    "alpha": CFG.ALPHA,
    "S_s_max": CFG.S_S_MAX,
    "G_max": CFG.G_MAX,
    "W_max": CFG.W_MAX,
    "P_irr": CFG.P_IRR,
    "A": CFG.A_PRICE,
    "B": CFG.B_PRICE,
    "delta_G": CFG.DELTA_G,
    "delta_W": CFG.DELTA_W,
})

if a.tv is not None:
    CFG.DP_TERMINAL = a.tv
    if a.tv == "min_price":
        CFG.DP_TERMINAL_PRICE = a.tvprice        # None keeps the B - A lower bound
    elif a.tv == "ramp":
        CFG.DP_TERMINAL_PRICE = a.tvtop          # None keeps lambda(0) = P_irr
    else:
        CFG.DP_TERMINAL_PRICE = None

if a.out:
    CFG.OUT_SUBDIR = a.out
    CFG.OUT_DIR = CFG.DATA_DIR / "mpc_results_" + CFG.OUT_SUBDIR
if a.arms:
    CFG.EXPERIMENTS = [s.strip() for s in a.arms.split(",") if s.strip()]
if a.cities:
    CFG.CITIES = [c.strip() for c in a.cities.split(",") if c.strip()]
sys.modules["mpc_config"] = CFG

import mpc_optimizer as MO                                   # noqa: E402

_Gs, _Ws = MO.action_grid(CFG.BGR_PARAMS)
_uG, _uW = np.unique(_Gs), np.unique(_Ws)
# arange(0, G_max + 1e-9, dG) silently truncates when the bound is not a multiple
# of the step, which would make the arms incomparable; check the endpoints.
_ok_grid = abs(float(MO.S_GRID[-1]) - CFG.S_S_MAX) < 1e-9 and abs(float(MO.S_GRID[0])) < 1e-9
_ok_act = abs(float(_uG[-1]) - CFG.G_MAX) < 1e-9 and abs(float(_uW[-1]) - CFG.W_MAX) < 1e-9
_ok_pack = (float(CFG.BGR_PARAMS["G_max"]) == CFG.G_MAX
            and float(CFG.BGR_PARAMS["S_s_max"]) == CFG.S_S_MAX
            and float(CFG.BGR_PARAMS["alpha"]) == CFG.ALPHA
            and float(CFG.BGR_PARAMS["W_max"]) == CFG.W_MAX
            and float(CFG.BGR_PARAMS["delta_G"]) == CFG.DELTA_G
            and float(CFG.BGR_PARAMS["delta_W"]) == CFG.DELTA_W)

print(f"[run] alpha={CFG.ALPHA:g}  beta={CFG.P_IRR:g}  S_s_max={CFG.S_S_MAX:g}  "
      f"G_max={CFG.G_MAX:g}  W_max={CFG.W_MAX:g}")
print(f"[run] LEAD_DAYS={CFG.LEAD_DAYS} (H={CFG.LEAD_DAYS - 1})  "
      f"terminal={CFG.DP_TERMINAL}  price={CFG.DP_TERMINAL_PRICE}")
print(f"[run] state grid: {len(MO.S_GRID)} points on [0, {MO.S_GRID[-1]:g}]  "
      f"actions: {_uG.size} G x {_uW.size} W = {_uG.size * _uW.size}")
print(f"[run] arms={CFG.EXPERIMENTS}")
print(f"[run] cities={CFG.CITIES}")
print(f"[run] out={CFG.OUT_DIR}")

if not (_ok_grid and _ok_pack and _ok_act):
    raise SystemExit("[run] the overrides did not reach the downstream modules")

import run_experiments as RE                                 # noqa: E402

if int(RE.LEAD_DAYS) != int(CFG.LEAD_DAYS):
    raise SystemExit(f"[run] LEAD_DAYS did not propagate (RE={RE.LEAD_DAYS} CFG={CFG.LEAD_DAYS})")

if a.dry:
    CFG.check(verbose=True)
    raise SystemExit(0)

RE.main()
