# -*- coding: utf-8 -*-

import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from scc_fit import fit_scc_params
from scc_transform import (scc_root, transform_kind, make_transform_fit,
                           load_transform, transform_to_dict)

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))

_PAIR_ROOT = Path(os.environ.get("PAIR_ROOT", str(DATA)))
PAIRED_DIR = _PAIR_ROOT / "paired"
SCC_DIR = scc_root()
TRANS_DIR = SCC_DIR / "transforms"
CLIM_DIR = SCC_DIR / "climatology"
PARAM_DIR = SCC_DIR / "scc_params"
PARAM_DIR.mkdir(parents=True, exist_ok=True)

CITIES = [c.strip() for c in os.environ.get(
    "SCC_CITIES",
    "KualaLumpur,Lagos,Mumbai,Guangzhou,Sydney,London,Chicago,Montreal").split(",")
    if c.strip()]

LEAD_DAYS = [int(x) for x in os.environ.get("SCC_LEADS", "1,2,3,4,5,6,7,8,9,10").split(",") if x.strip()]
TRAIN_START = "2018-01-01"
TRAIN_END = "2020-12-31"

X_C = 0.01
Y_C = 0.2

def load_obs_transform(city):
    return load_transform(TRANS_DIR / f"{city}_obs.json")

def load_monthly_clim(city):
    clim = pd.read_csv(CLIM_DIR / f"{city}.csv")
    mu = np.zeros(13)
    sg = np.zeros(13)
    for _, row in clim.iterrows():
        k = int(row['month'])
        mu[k] = row['mu']
        sg[k] = row['sigma']
    return mu, sg

def main():
    print("=" * 78)
    print(f"Step 2: forecast transform ({transform_kind()}, shared) + SCC 5-param estimation")
    print(f"Training period: {TRAIN_START} ~ {TRAIN_END}")
    print(f"Data root: {SCC_DIR}")
    print("=" * 78)

    rows = []

    for city in CITIES:
        print(f"\n[{city}]")
        tr_obs = load_obs_transform(city)
        mu_o, sigma_o = load_monthly_clim(city)

        paired = pd.read_csv(PAIRED_DIR / f"{city}.csv",
                             parse_dates=["valid_date"])
        paired = paired[(paired["valid_date"] >= TRAIN_START) &
                        (paired["valid_date"] <= TRAIN_END)]

        all_fc_values = []
        for lead in LEAD_DAYS:
            sub = paired[paired["lead_day"] == lead]
            if len(sub) < 50:
                continue
            all_fc_values.append(sub["precip_mm"].values)

        if not all_fc_values:

            continue

        all_fc = np.concatenate(all_fc_values)
        tr_fc = make_transform_fit(all_fc, z_c=X_C, verbose=False)

        if tr_fc.start_nll_spread is not None and tr_fc.start_nll_spread > 5:
            print(f"  [warn] forecast transform: NLL spread across starts "
                  f"= {tr_fc.start_nll_spread:.2f}")

        with open(TRANS_DIR / f"{city}_fc_shared.json", 'w') as fp:
            json.dump(transform_to_dict(tr_fc), fp, indent=2)

        f_c_shared = float(tr_fc.transform(np.array([X_C]))[0])
        o_c_val = float(tr_obs.transform(np.array([Y_C]))[0])

        for lead in LEAD_DAYS:
            sub = paired[paired["lead_day"] == lead].copy()
            if len(sub) < 100:
                print(f"  lead={lead}: n={len(sub)} < 100, skip")
                continue

            fc = sub["precip_mm"].values
            obs = sub["obs_mm"].values
            month = sub["valid_date"].dt.month.values

            f_t = tr_fc.transform(fc)
            o_t = tr_obs.transform(obs)

            params = fit_scc_params(
                f_t, o_t, month, mu_o, sigma_o,
                f_c_shared, o_c_val, verbose=False,
            )
            params.update({
                'city': city,
                'lead_day': lead,
                'train_start': TRAIN_START,
                'train_end': TRAIN_END,
                'f_c': f_c_shared,
                'o_c': o_c_val,
                'forecast_transform': 'shared_across_leads',
            })
            with open(PARAM_DIR / f"{city}_lead{lead}.json", 'w') as fp:
                json.dump(params, fp, indent=2)

            print(f"  lead={lead}  n={len(sub):4d}  "
                  f"a={params['a']:7.3f}  b={params['b']:6.3f}  "
                  f"c={params['c']:6.3f}  d={params['d']:6.3f}  "
                  f"r={params['r']:.3f}  "
                  f"nll={params['nll']:8.1f}  "
                  f"spread={params['nll_spread']:.2f}")

            rows.append({
                'city': city,
                'lead_day': lead,
                'n': params['n'],
                'a': round(params['a'], 4),
                'b': round(params['b'], 4),
                'c': round(params['c'], 4),
                'd': round(params['d'], 4),
                'r': round(params['r'], 4),
                'nll': round(params['nll'], 2),
                'nll_spread': round(params['nll_spread'], 2),
            })

    summary = pd.DataFrame(rows)
    out_csv = SCC_DIR / "step2_summary.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)

    print(f"Forecast transforms: {TRANS_DIR}")
    print(f"SCC params: {PARAM_DIR}")
    print(f"Summary: {out_csv}")
    print("=" * 78)

if __name__ == "__main__":
    main()
