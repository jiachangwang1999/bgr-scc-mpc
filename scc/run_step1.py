# -*- coding: utf-8 -*-

import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from climatology import fit_observation_climatology
from scc_transform import (scc_root, transform_kind, make_transform_fit,
                           transform_to_dict)

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
GSOD_DIR = DATA / "gsod_merged"
SCC_DIR = scc_root()
TRANS_DIR = SCC_DIR / "transforms"
CLIM_DIR = SCC_DIR / "climatology"
TRANS_DIR.mkdir(parents=True, exist_ok=True)
CLIM_DIR.mkdir(parents=True, exist_ok=True)

CLIM_PERIOD = {
    "KualaLumpur": ("2001-01-01", "2017-12-31"),
    "Lagos":       ("2009-01-01", "2017-12-31"),
    "Mumbai":      ("2001-01-01", "2017-12-31"),
    "Guangzhou":   ("2001-01-01", "2017-12-31"),
    "Sydney":      ("2001-01-01", "2017-12-31"),
    "London":      ("2001-01-01", "2017-12-31"),
    "Chicago":     ("2001-01-01", "2017-12-31"),
    "Montreal":    ("2001-01-01", "2017-12-31"),
}

O_C = 0.2

def check_transform(tr, city):
    """Print warnings for boundary / extreme parameters."""
    warns = []
    if getattr(tr, 'kind', 'logsinh') == 'logsinh':
        if tr.eps < 1e-4:
            warns.append(f"eps~0 ({tr.eps:.2e}), near log transform")
        if tr.lam < 0.3:
            warns.append(f"lam small ({tr.lam:.4f}), near linear transform")
    else:

        if tr.lam < 0.1:
            warns.append(f"lambda small ({tr.lam:.4f})")
        if tr.lam > 0.9:
            warns.append(f"lambda large ({tr.lam:.4f}), power transform near linear")
    if abs(tr.mu) > 10:
        warns.append(f"|mu| large ({tr.mu:.2f})")
    if tr.sigma > 5:
        warns.append(f"sigma large ({tr.sigma:.2f})")
    if tr.start_nll_spread is not None and tr.start_nll_spread > 5:
        warns.append(f"large NLL spread across starts (spread={tr.start_nll_spread:.2f}), possibly multimodal")
    for w in warns:
        print(f"  [warn] {w}")

def main():
    print("=" * 70)
    print(f"Step 1: {transform_kind()} transform + observation climatology")
    print(f"Data root: {SCC_DIR}")
    print("=" * 70)

    summary_rows = []

    for city, (start, end) in CLIM_PERIOD.items():
        print(f"\n[{city}]")

        obs = pd.read_csv(GSOD_DIR / f"{city}.csv", parse_dates=["DATE"])
        obs_clim = obs[(obs["DATE"] >= start) & (obs["DATE"] <= end)]
        obs_clim = obs_clim.dropna(subset=["PRCP_mm"])
        n_days = len(obs_clim)
        n_wet = int((obs_clim["PRCP_mm"] > O_C).sum())

        # --- 1. Fit transform ---
        tr_obs = make_transform_fit(
            obs_clim["PRCP_mm"].values, z_c=O_C, verbose=True
        )
        print(f"  {tr_obs}")
        check_transform(tr_obs, city)

        tr_data = transform_to_dict(tr_obs)
        with open(TRANS_DIR / f"{city}_obs.json", 'w') as f:
            json.dump(tr_data, f, indent=2)

        # --- 2. Monthly climatology ---
        clim = fit_observation_climatology(
            obs, tr_obs, O_C,
            time_col='DATE', value_col='PRCP_mm',
            start=start, end=end,
        )
        clim.to_csv(CLIM_DIR / f"{city}.csv", index=False)

        # --- 3. Diagnostics ---
        clim_raw = []
        for _, row in clim.iterrows():
            mu_o = row['mu']
            sigma_o = row['sigma']
            median_raw = float(tr_obs.inverse_clipped(np.array([mu_o]))[0])
            p16 = float(tr_obs.inverse_clipped(np.array([mu_o - sigma_o]))[0])
            p84 = float(tr_obs.inverse_clipped(np.array([mu_o + sigma_o]))[0])
            clim_raw.append({
                'month': int(row['month']),
                'median_mm': round(median_raw, 2),
                'p16_mm': round(p16, 2),
                'p84_mm': round(p84, 2),
                'n_days': int(row['n']),
                'n_wet': int(row['n_wet']),
            })
        clim_raw = pd.DataFrame(clim_raw)
        print(clim_raw.to_string(index=False))

        summary_rows.append({
            'city': city,
            'kind': getattr(tr_obs, 'kind', 'logsinh'),
            'n_days': n_days,
            'n_wet': n_wet,
            'wet_pct': round(n_wet/n_days*100, 1),
            'eps': round(tr_obs.eps, 4),
            'lam': round(tr_obs.lam, 4),
            'c': round(tr_obs.c, 2),
            'mu': round(tr_obs.mu, 4),
            'sigma': round(tr_obs.sigma, 4),
            'nll': round(tr_obs.nll, 2),
            'nll_spread': round(tr_obs.start_nll_spread, 2)
                if tr_obs.start_nll_spread is not None else None,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SCC_DIR / "step1_summary.csv",
                   index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)

    print(f"Transforms: {TRANS_DIR}")
    print(f"Climatology: {CLIM_DIR}")
    print(f"Summary: {SCC_DIR / 'step1_summary.csv'}")
    print("=" * 70)

    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
