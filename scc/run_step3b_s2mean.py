# -*- coding: utf-8 -*-
"""Write the conditional-mean rainfall series E[o | f] that the S2 arm uses.

``scc_calibrate.py`` writes a 500-sample Monte-Carlo estimate of the conditional
mean into ``calibrated/<city>_lead<L>_S2.csv``.  The MPC input requires a smoother
estimate, so this step recomputes the same quantity with a much larger sample
(``N_INNER`` inner draws for the mean, ``N_OUTER`` outer draws for the
back-transform) and writes it to ``calibrated_s2mean/``.

The two directories serve different purposes and both are needed:

    calibrated/          S2 (500 draws) and S3 (50 members) from step 3
    calibrated_s2mean/   S2 with the larger sample, used as the MPC mean forecast

Run after ``scc_calibrate.py``:

    python scc/run_step3b_s2mean.py                 # all cities, leads 1-10
    python scc/run_step3b_s2mean.py Chicago London  # a subset
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MPC_DIR = ROOT / "mpc"
if str(MPC_DIR) not in sys.path:
    sys.path.insert(0, str(MPC_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scipy.stats import norm                 # noqa: E402
from dp_dist import CityDist, P_EXTREME      # noqa: E402
from scc_transform import scc_root           # noqa: E402

DATA = Path(os.environ.get("MPC_DATA_DIR", str(ROOT / "data")))
SCC_ROOT = scc_root()

PAIR_ROOT = Path(os.environ.get("PAIR_ROOT", str(DATA)))
PAIRED_DIR = PAIR_ROOT / "paired_fc"
OUT_DIR = SCC_ROOT / "calibrated_s2mean"

CITIES = [c.strip() for c in os.environ.get(
    "SCC_CITIES",
    "KualaLumpur,Lagos,Mumbai,Guangzhou,Sydney,London,Chicago,Montreal").split(",")
    if c.strip()]

LEADS = [int(x) for x in os.environ.get(
    "SCC_LEADS", "1,2,3,4,5,6,7,8,9,10").split(",") if x.strip()]

# The evaluation starts on 2021-01-01; a valid date is shifted back by the
# longest lead so that forecast dates near the start are kept.
VALID_FROM = os.environ.get(
    "SCC_VALID_FROM",
    (pd.Timestamp("2021-01-01")
     - pd.Timedelta(days=max(LEADS) + 3)).strftime("%Y-%m-%d"))
VALID_TO = os.environ.get("SCC_VALID_TO", "2024-12-31")

N_INNER = 1024
N_OUTER = 24


def build_one(city, lead, city_dist):
    df = pd.read_csv(PAIRED_DIR / f"{city}.csv",
                     parse_dates=["forecast_date", "valid_date"])
    df = df[(df["valid_date"] >= VALID_FROM) &
            (df["valid_date"] <= VALID_TO) &
            (df["lead_day"] == lead)].copy()
    n_before = len(df)
    df = df.dropna(subset=["precip_mm"]).reset_index(drop=True)
    n_dropped = n_before - len(df)
    if len(df) == 0:
        return None, {"n": 0, "n_dropped": n_dropped}

    fc = df["precip_mm"].to_numpy(dtype=float)
    vd = pd.DatetimeIndex(df["valid_date"])

    p1 = city_dist.params[lead]
    mu_f = p1["a"] + p1["b"] * city_dist.mu_o[vd.month.to_numpy()]
    sf = p1["c"] + p1["d"] * city_dist.sigma_o[vd.month.to_numpy()]
    f_t = city_dist.tr_fc.transform(fc)
    phi = norm.cdf(f_t, loc=mu_f, scale=sf)
    n_extreme = int((phi > P_EXTREME).sum())
    dry = f_t <= float(p1["f_c"])

    s2 = city_dist.conditional_mean(lead, vd, fc,
                                    n_inner=N_INNER, n_outer=N_OUTER)

    out = pd.DataFrame({
        "forecast_date": df["forecast_date"].to_numpy(),
        "lead_day": lead,
        "valid_date": df["valid_date"].to_numpy(),
        "precip_mm_S2": np.round(s2, 3),
    })
    diag = {
        "n": len(df), "n_dropped": n_dropped,
        "dry_frac": round(float(dry.mean()), 4),
        "n_extreme": n_extreme,
        "S2_mean": round(float(s2.mean()), 3),
        "S2_max": round(float(s2.max()), 2),
        "S2_zero_frac": round(float((s2 < 0.05).mean()), 4),
    }
    return out, diag


def main():
    cities = [c for c in sys.argv[1:] if c in CITIES] or CITIES
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"Conditional mean E[o|f] with N_INNER={N_INNER}, N_OUTER={N_OUTER}")
    print(f"  cities : {', '.join(cities)}")
    print(f"  leads  : {LEADS[0]}-{LEADS[-1]}")
    print(f"  valid  : {VALID_FROM} to {VALID_TO}")
    print(f"  output : {OUT_DIR}")
    print("=" * 100)

    rows = []
    for city in cities:
        cd = CityDist(city)
        for lead in LEADS:
            if lead not in cd.params:
                print(f"  [skip] {city} lead={lead}: no fitted parameters")
                continue
            new_df, diag = build_one(city, lead, cd)
            if new_df is None:
                print(f"  [skip] {city} lead={lead}: no paired days")
                continue
            new_df.to_csv(OUT_DIR / f"{city}_lead{lead}_S2.csv",
                          index=False, encoding="utf-8-sig")

            print(f"  {city:<12s} lead={lead:2d}  n={diag['n']:4d}"
                  f"  dry_frac={diag['dry_frac']:.3f}"
                  f"  truncated={diag['n_extreme']:4d}"
                  f"  mean={diag['S2_mean']:7.3f}"
                  f"  max={diag['S2_max']:7.2f}"
                  f"  zero_frac={diag['S2_zero_frac']:.3f}", flush=True)

            rec = {"city": city, "lead_day": lead,
                   "obs_max": round(cd.obs_max, 2)}
            rec.update(diag)
            rows.append(rec)

    summ = pd.DataFrame(rows)
    summ_path = SCC_ROOT / "s2mean_summary.csv"
    summ.to_csv(summ_path, index=False, encoding="utf-8-sig")

    print("=" * 100)
    print(f"{len(summ)} series written, summary: {summ_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
