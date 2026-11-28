# -*- coding: utf-8 -*-
"""Single source of parameters for the blue-green roof model and the MPC experiments.

Every module in ``mpc/`` takes its constants from here; none of them hard-code a
number.  The values below are the ones used for the paper:

    H = 10 days of forecast (``LEAD_DAYS = 11`` counts the current day),
    S_s_max = 200 mm, no controlled supply (``G_max = 0``, release only),
    alpha = beta = 1 (overflow and irrigation carry the same unit price),
    release grid 10 mm, state grid 801 points, tie-break = minpos.

Run ``python mpc/mpc_config.py`` to print a self-check of the configuration.
"""

from pathlib import Path
import os

# Project root = the folder that holds data/, scc/ and mpc/.  Override with
# MPC_DATA_DIR if the data live somewhere else.
DATA_DIR = Path(os.environ.get("MPC_DATA_DIR",
                               str(Path(__file__).resolve().parents[1] / "data")))

OUT_SUBDIR = os.environ.get("MPC_OUT_SUBDIR", "paper")

CLIM_START = "2001-01-01"
CLIM_END = "2017-12-31"

TRAIN_START = "2018-01-01"
TRAIN_END = "2020-12-31"

EVAL_START = "2021-01-01"
EVAL_END = os.environ.get("MPC_EVAL_END", "2024-12-21")

SUMMARY_MONTHS = list(range(1, 13))

CITIES = ["KualaLumpur", "Lagos", "Mumbai", "Guangzhou",
          "Sydney", "London", "Chicago", "Montreal"]

EXPERIMENTS = ["S0", "S1", "S2", "S3", "S4"]

LEAD_DAYS = int(os.environ.get("MPC_LEAD_DAYS", "11"))

ENSEMBLE_M = 50

L = 1.0

THETA_F = 0.19

THETA_W = 0.05

H = 100.0

S_S_MAX = 200.0

ET_CONST = 3.0

G_MAX = 0.0

W_MAX = 200.0

ALPHA = 1.0

P_IRR_MULT = 1.0

A_PRICE = 0.0
B_PRICE = 1.0

T_P = 7.0

TERMINAL_WATER_VALUE = 0.0

DELTA_G = 1.0
DELTA_W = 10.0

TIEBREAK = "minpos"
TIEBREAK_TOL = 1e-6

MPC_MODE = "dp"

DP_S_GRID_N = 801

DP_QUANT_BOUNDS = (0.0, 0.002, 0.010, 0.025, 0.050, 0.100, 0.180, 0.280,
                   0.390, 0.500, 0.610, 0.720, 0.820, 0.900, 0.950, 0.975,
                   0.990, 0.998, 1.0)

DP_QUANT_LEVELS = tuple(
    round(0.5 * (DP_QUANT_BOUNDS[i] + DP_QUANT_BOUNDS[i + 1]), 6)
    for i in range(len(DP_QUANT_BOUNDS) - 1))
N_QUANTILES = len(DP_QUANT_LEVELS)          # 18

CLIM_QUANTILES = DP_QUANT_LEVELS
CLIM_QUANT_BOUNDS = DP_QUANT_BOUNDS

DP_TERMINAL = "ramp"
DP_TERMINAL_PRICE = None

DP_WRITE_DIAGNOSTICS = False

SCC_P_EXTREME = 1.0 - 0.01 / 365.0

S_G0_FRAC = 0.5

S_S0 = 0.0

S0_G_FRAC = 1.0
S0_W = 0.0

MISSING_OBS_POLICY = "drop"

FILL_FC_LEAD = 1

FILL_FC_SOURCE = "S2"

FC_MISSING_FALLBACK = "clim"

USABLE_DAY_RULE = "A"

WRITE_FILLED_DAYS = True

WRITE_DAILY_TABLES = False

import numpy as np  # noqa: E402

S_G_MAX = (THETA_F - THETA_W) * H
S_G0 = S_G0_FRAC * S_G_MAX
S0_G_RATE = G_MAX * S0_G_FRAC
P_MAX = A_PRICE + B_PRICE
P_IRR = P_IRR_MULT * P_MAX
O_PENALTY = ALPHA * P_MAX

BGR_PARAMS = {
    'L': L,
    'theta_f': THETA_F,
    'theta_w': THETA_W,
    'h': H,
    'S_s_max': S_S_MAX,
    'ET': ET_CONST,
    'G_max': G_MAX,
    'W_max': W_MAX,
    'alpha': ALPHA,
    'A': A_PRICE,
    'B': B_PRICE,
    'T_p': T_P,

    'P_irr': P_IRR,

    'delta_G': DELTA_G,
    'delta_W': DELTA_W,

    'terminal_water_value': TERMINAL_WATER_VALUE,
}

GSOD_DIR = DATA_DIR / "gsod_merged"

_SCC_ROOT = Path(os.environ.get("SCC_ROOT", str(DATA_DIR / "scc")))
CAL_DIR = _SCC_ROOT / "calibrated"

S2_DIR = _SCC_ROOT / os.environ.get("MPC_S2_SUBDIR", "calibrated_s2mean")
CAL_SHUF_DIR = _SCC_ROOT / "calibrated_shuffled"

_REQUIRE_S3_SHUF = os.environ.get("MPC_REQUIRE_S3_SHUF", "0") == "1"

TIGGE_DIR = Path(os.environ.get("TIGGE_DIR_ENV", str(DATA_DIR / "tigge_cities")))
OUT_DIR = DATA_DIR / ("mpc_results" + (f"_{OUT_SUBDIR}" if OUT_SUBDIR else ""))

MAX_ENUM_STATES = 5e8

def enum_scale(lead_days=None):

    lead_days = LEAD_DAYS if lead_days is None else lead_days
    n_G = len(np.arange(0, G_MAX + 1e-9, DELTA_G))
    n_W = len(np.arange(0, W_MAX + 1e-9, DELTA_W))
    combos = (n_G * n_W) ** lead_days
    return n_G, n_W, combos, combos * ENSEMBLE_M

def check(verbose=True):
    """Validate the configuration and the presence of the input files.

    Returns the list of hard problems; warnings are printed when ``verbose``.
    """
    problems = []
    warns = []

    n_G, n_W, combos, states = enum_scale()
    if MPC_MODE == "saa" and states > MAX_ENUM_STATES:
        problems.append(
            f"MPC enumeration too large: {n_G} G values x {n_W} W values -> {combos:,} "
            f"combinations x M={ENSEMBLE_M} = {states:.3g} > limit {MAX_ENUM_STATES:.0e}. "
            f"mpc_optimizer raises on this; increase DELTA_G/DELTA_W or reduce W_MAX.")
    if MPC_MODE not in ("saa", "dp"):
        problems.append(f"MPC_MODE({MPC_MODE!r}) must be 'saa' or 'dp'")
    if MPC_MODE == "dp":
        if DP_S_GRID_N < 5:
            problems.append(f"DP_S_GRID_N({DP_S_GRID_N}) is too small, at least 5")
        for nm, bb in (("DP_QUANT_BOUNDS", DP_QUANT_BOUNDS),
                       ("CLIM_QUANT_BOUNDS", CLIM_QUANT_BOUNDS)):
            arr = list(bb)
            if len(arr) < 4:
                problems.append(f"{nm} needs at least 4 boundaries")
            elif arr[0] != 0.0 or arr[-1] != 1.0:
                problems.append(f"{nm} must start at 0.0 and end at 1.0: {arr}")
            elif any(arr[i] >= arr[i + 1] for i in range(len(arr) - 1)):
                problems.append(f"{nm} must be strictly increasing: {arr}")
            elif any((a < 0 or a > 1) for a in arr):
                problems.append(f"{nm} must lie in [0, 1]: {arr}")
        if DP_TERMINAL not in ("min_price", "none", "ramp", "ramp_sale"):
            problems.append(
                f"DP_TERMINAL({DP_TERMINAL!r}) must be one of "
                f"'min_price', 'none', 'ramp', 'ramp_sale'")
        if DP_TERMINAL_PRICE is not None:
            if not isinstance(DP_TERMINAL_PRICE, (int, float)):
                problems.append(
                    f"DP_TERMINAL_PRICE({DP_TERMINAL_PRICE!r}) must be None or a number")
            elif not (0.0 <= DP_TERMINAL_PRICE <= P_MAX):
                warns.append(
                    f"DP_TERMINAL_PRICE({DP_TERMINAL_PRICE}) is outside the price range "
                    f"[0, P_max={P_MAX:.2f}]; above P_max the model refuses to release")

    if not (0.0 <= THETA_W < THETA_F <= 1.0):
        problems.append(f"theta_w({THETA_W}) must be < theta_f({THETA_F}), both in [0, 1]")
    if S_S_MAX <= 0:
        problems.append(f"S_s_max({S_S_MAX}) must be > 0")

    if G_MAX < 0:
        problems.append(f"G_max({G_MAX}) must not be negative")
    elif G_MAX == 0:
        warns.append(
            "G_max = 0 turns off the controlled supply (G = 0): the only action left is "
            "the release W, B_t = -P_irr*I_r - alpha*P_max*O, and NO CONTROL leaves the "
            "roof untouched. Ignore this warning if that is the intended setting")
    if W_MAX < 0:
        problems.append(f"W_max({W_MAX}) must not be negative")

    if ALPHA < 0:
        problems.append(
            f"alpha({ALPHA}) must not be negative: a negative penalty rewards overflow")
    elif ALPHA == 0.0:
        warns.append(
            "alpha = 0 removes the overflow penalty entirely, so MPC has no incentive to "
            "avoid overflow and the forecast channel between RAW and CALIBRATED weakens. "
            "Ignore this warning if it is a deliberate control")
    elif ALPHA < 1.0:
        warns.append(
            f"alpha({ALPHA}) < 1: the overflow penalty ({O_PENALTY:.2f}) falls below the "
            f"maximum water price ({P_MAX:.2f}), so overflow costs little and the forecast "
            f"channel weakens (a note, not an error)")
    if P_IRR_MULT < 0:
        problems.append(f"P_IRR_MULT({P_IRR_MULT}) must not be negative")

    if not (A_PRICE >= 0.0 and B_PRICE > 0.0):
        problems.append(
            "B_price must be > 0 and A_price must be >= 0 (A = 0 gives a constant price)")
    if A_PRICE > B_PRICE:
        warns.append(f"A_price({A_PRICE}) > B_price({B_PRICE}) makes the price P_t negative")

    if isinstance(TERMINAL_WATER_VALUE, str):
        if TERMINAL_WATER_VALUE != "price":
            problems.append(
                f"TERMINAL_WATER_VALUE({TERMINAL_WATER_VALUE!r}) must be 'price' or a number")
    elif isinstance(TERMINAL_WATER_VALUE, (int, float)):
        if TERMINAL_WATER_VALUE < 0:
            problems.append(
                f"TERMINAL_WATER_VALUE({TERMINAL_WATER_VALUE}) must not be negative: "
                f"a negative storage value rewards release")
        elif TERMINAL_WATER_VALUE > P_MAX:
            warns.append(
                f"TERMINAL_WATER_VALUE({TERMINAL_WATER_VALUE}) > P_max({P_MAX:.2f}): "
                f"stored water costs more than an overflow, so the model refuses to release")
    else:
        problems.append(
            f"TERMINAL_WATER_VALUE({TERMINAL_WATER_VALUE!r}) must be 'price' or a number")
    if DELTA_G <= 0 or DELTA_W <= 0:
        problems.append("DELTA_G and DELTA_W must be > 0")
    if S0_G_RATE > G_MAX:
        problems.append(f"the NO CONTROL supply rate({S0_G_RATE}) exceeds G_max({G_MAX})")

    if S0_W != 0.0:
        warns.append(f"S0_W = {S0_W} is not 0: NO CONTROL is defined as a no-release run")

    if MISSING_OBS_POLICY not in ("fill_fc", "drop"):
        problems.append(
            f"MISSING_OBS_POLICY({MISSING_OBS_POLICY!r}) must be 'fill_fc' or 'drop'")
    if MISSING_OBS_POLICY == "drop" and USABLE_DAY_RULE not in ("A", "B", "C"):
        problems.append(f"USABLE_DAY_RULE({USABLE_DAY_RULE!r}) must be 'A', 'B' or 'C'")
    if MISSING_OBS_POLICY == "fill_fc" and FILL_FC_LEAD not in (1, 2, 3, 4):
        problems.append(f"FILL_FC_LEAD({FILL_FC_LEAD}) must be in 1..4")
    if MISSING_OBS_POLICY == "fill_fc" and FILL_FC_SOURCE not in ("S2", "tigge"):
        problems.append(
            f"FILL_FC_SOURCE({FILL_FC_SOURCE!r}) must be 'S2' or 'tigge'")
    if FC_MISSING_FALLBACK not in ("clim", "truth"):
        problems.append(
            f"FC_MISSING_FALLBACK({FC_MISSING_FALLBACK!r}) must be 'clim' or 'truth'")
    if not SUMMARY_MONTHS:
        problems.append("SUMMARY_MONTHS must not be empty")
    elif any((m not in range(1, 13)) for m in SUMMARY_MONTHS):
        problems.append(f"SUMMARY_MONTHS must hold month numbers 1..12: {SUMMARY_MONTHS}")

    import datetime as _dt
    try:
        d_clim = (_dt.date.fromisoformat(CLIM_END) - _dt.date.fromisoformat(CLIM_START)).days + 1
        d_train = (_dt.date.fromisoformat(TRAIN_END) - _dt.date.fromisoformat(TRAIN_START)).days + 1
        d_eval = (_dt.date.fromisoformat(EVAL_END) - _dt.date.fromisoformat(EVAL_START)).days + 1
        if d_clim <= 0 or d_train <= 0 or d_eval <= 0:
            problems.append("a time window ends before it starts")
        if not (CLIM_END < TRAIN_START and TRAIN_END < EVAL_START):
            warns.append("the three windows overlap; climatology < training < evaluation "
                         "should be strictly ordered")
    except ValueError as e:
        problems.append(f"a time window is not in YYYY-MM-DD format: {e}")
        d_clim = d_train = d_eval = 0

    missing = []
    for c in CITIES:
        if not (GSOD_DIR / f"{c}.csv").exists():
            missing.append(f"obs {c}")
        if not (TIGGE_DIR / f"{c}.csv").exists():
            missing.append(f"TIGGE {c}")

        for k in range(1, LEAD_DAYS):
            if not (S2_DIR / f"{c}_lead{k}_S2.csv").exists():
                missing.append(f"S2mean {c}_lead{k}")
            if not (CAL_DIR / f"{c}_lead{k}_S2.csv").exists():
                missing.append(f"S2mc {c}_lead{k}")

            if _REQUIRE_S3_SHUF and not (CAL_SHUF_DIR / f"{c}_lead{k}_S3.csv").exists():
                missing.append(f"S3shuf {c}_lead{k}")
    if missing:
        warns.append(f"{len(missing)} input files are missing: {missing[:8]}"
                     + ("..." if len(missing) > 8 else ""))

    if verbose:
        bar = "=" * 78
        print(bar)
        print("  blue-green roof / MPC configuration")
        print(bar)
        print(f"  model     L={L} m  theta_f={THETA_F}  theta_w={THETA_W}  h={H} mm")
        print(f"  storage   S_s_max = {S_S_MAX} mm, {DP_S_GRID_N} state points")
        print(f"  actions   G_max = {G_MAX} mm/d   W_max = {W_MAX} mm/d   "
              f"dG = {DELTA_G}   dW = {DELTA_W}")
        print(f"  prices    A = {A_PRICE}   B = {B_PRICE}   P_max = {P_MAX}   "
              f"P_irr = {P_IRR}   overflow penalty = {O_PENALTY}")
        print(f"  horizon   LEAD_DAYS = {LEAD_DAYS} (H = {LEAD_DAYS - 1})   "
              f"ensemble M = {ENSEMBLE_M}")
        print(f"  windows   clim {CLIM_START}..{CLIM_END} ({d_clim} d)   "
              f"train {TRAIN_START}..{TRAIN_END} ({d_train} d)   "
              f"eval {EVAL_START}..{EVAL_END} ({d_eval} d)")
        print(f"  cities    {len(CITIES)}: {', '.join(CITIES)}")

        if MPC_MODE == "dp":
            _price = (DP_TERMINAL_PRICE if DP_TERMINAL_PRICE is not None
                      else B_PRICE - A_PRICE)
            _t_desc = {
                "min_price": f"backward DP, terminal V_{LEAD_DAYS - 1} = lowest price x S_s "
                             f"= {_price:.2f} S_s"
                             + (" (B - A)" if DP_TERMINAL_PRICE is None
                                else " (DP_TERMINAL_PRICE)"),
                "none": f"backward DP, terminal V_{LEAD_DAYS - 1} = 0 (regression anchor)",
                "ramp": f"backward DP, terminal V_{LEAD_DAYS - 1} = integral of lambda(s), "
                        "lambda(s) = P_irr (1 - S_s/S_s_max), zero at full storage",
                "ramp_sale": f"backward DP, terminal V_{LEAD_DAYS - 1} = integral of "
                             "lambda(s), lambda(s) falling from P_irr to the sale price",
            }.get(DP_TERMINAL, "(invalid value, see the list above)")
            print(f"  MPC_MODE = 'dp'   {_t_desc}")
        else:
            print(f"  MPC_MODE = {MPC_MODE!r}")

        if MISSING_OBS_POLICY == "drop":
            _rule_desc = {
                "A": "only the observation of the day has to exist",
                "B": "the observations of t..t+3 must all exist",
                "C": "B plus a forecast for every arm (smallest sample)",
            }.get(USABLE_DAY_RULE, "(invalid value)")
            print(f"  MISSING_OBS_POLICY = 'drop', rule {USABLE_DAY_RULE}: {_rule_desc}")
        else:
            print(f"  MISSING_OBS_POLICY = 'fill_fc', source {FILL_FC_SOURCE} "
                  f"lead {FILL_FC_LEAD}")

        print(bar)
        if problems:
            print(f"  {len(problems)} problem(s) must be fixed:")
            for p in problems:
                print(f"    - {p}")
        else:
            print("  no blocking problem")
        if warns:
            print(f"  {len(warns)} warning(s):")
            for w in warns:
                print(f"    - {w}")
        print(bar)

    return problems

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    probs = check()
    raise SystemExit(1 if probs else 0)
