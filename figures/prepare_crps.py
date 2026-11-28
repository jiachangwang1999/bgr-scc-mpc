# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
SCC = Path(os.environ.get("SCC_ROOT", str(DATA / "scc")))
PAIR = Path(os.environ.get("PAIR_ROOT", str(DATA)))
# Conditional-mean series the MPC S2 arm uses (scc/run_step3b_s2mean.py).
S2_SUBDIR = os.environ.get("SCC_S2_SUBDIR", "calibrated_s2mean")
OUT = Path(__file__).resolve().parents[1] / "figures_out"
OUT.mkdir(parents=True, exist_ok=True)

CITIES = ["Sydney", "KualaLumpur", "Lagos", "Mumbai",
          "Guangzhou", "Chicago", "Montreal", "London"]
LEADS = list(range(1, 11))
EV_S = pd.Timestamp("2021-01-01")
EV_E = pd.Timestamp("2024-12-21")

def crps_ens(ens, obs):
    N = ens.shape[1]
    e1 = np.abs(ens - obs[:, None]).mean(axis=1)
    xs = np.sort(ens, axis=1)
    j = np.arange(1, N + 1)
    e2 = 2.0 * np.sum((2 * j - N - 1) * xs, axis=1) / (N * N)
    return e1 - 0.5 * e2

def collect(scc_root, leads, pair_root=PAIR):
    rows = []
    for city in CITIES:
        g = pd.read_csv(DATA / "gsod_merged" / f"{city}.csv", parse_dates=["DATE"])
        obs_all = g.set_index("DATE")["PRCP_mm"].sort_index()
        tig = pd.read_csv(pair_root / "tigge_cities" / f"{city}.csv",
                          parse_dates=["valid_date"])
        s1_all = {k: dict(zip(sub["valid_date"], sub["precip_mm"].astype(float)))
                  for k, sub in tig.groupby("lead_day")}
        for lead in leads:
            p2 = scc_root / S2_SUBDIR / f"{city}_lead{lead}_S2.csv"
            p3 = scc_root / "calibrated" / f"{city}_lead{lead}_S3.csv"
            if not (p2.exists() and p3.exists()):
                continue
            d3 = pd.read_csv(p3, parse_dates=["valid_date"]).sort_values(["valid_date", "member"])
            ens_map = {vd: sub["precip_mm_S3"].values.astype(np.float64)
                       for vd, sub in d3.groupby("valid_date", sort=False)}
            d2 = pd.read_csv(p2, parse_dates=["valid_date"])
            mean_map = dict(zip(d2["valid_date"], d2["precip_mm_S2"].astype(float)))

            vd = set(s1_all.get(lead, {})) & set(ens_map) & set(mean_map)
            vd = [d for d in sorted(vd)
                  if EV_S <= d <= EV_E and not pd.isna(obs_all.get(d, np.nan))]
            if not vd:
                continue
            idx = pd.DatetimeIndex(vd)
            y = obs_all.reindex(idx).values.astype(float)
            x1 = np.array([s1_all[lead][d] for d in idx])
            xmn = np.array([mean_map[d] for d in idx])
            E = np.stack([ens_map[d] for d in idx])
            rows.append(dict(city=city, lead=lead, n=len(vd),
                             raw=np.abs(x1 - y).mean(),
                             mean=np.abs(xmn - y).mean(),
                             ens=crps_ens(E, y).mean()))
    return pd.DataFrame(rows)

new = collect(SCC, LEADS)
new.to_csv(OUT / "crps_h10.csv", index=False, encoding="utf-8-sig")

print("=" * 96)
print("MAE of the raw forecast (RAW), the conditional mean (MEAN) and the")
print("CRPS of the calibrated 50-member ensemble (DIS), by lead time")
print("=" * 96)
b = new.groupby("lead")[["raw", "mean", "ens"]].mean()
n_by_lead = new.groupby("lead")["n"].mean()
print(f"{'lead':>4s}{'RAW':>8s}{'MEAN':>8s}{'DIS':>7s}{'n':>6s}")
for ld, r in b.iterrows():
    print(f"{ld:>4d}{r.raw:>8.2f}{r['mean']:>8.2f}{r.ens:>7.2f}"
          f"{int(n_by_lead[ld]):>6d}")

print()
print("=" * 96)
print("By city, averaged over lead times 1-10; last three columns are the")
print("percentage reduction relative to RAW, and DIS relative to MEAN")
print("=" * 96)
c = new.groupby("city")[["raw", "mean", "ens"]].mean().loc[CITIES]
print(f"{'city':<12s}{'RAW':>7s}{'MEAN':>7s}{'DIS':>7s}{'vs RAW':>9s}{'vs RAW':>9s}{'DIS/MEAN':>10s}")
for city, r in c.iterrows():
    print(f"{city:<12s}{r.raw:>7.2f}{r['mean']:>7.2f}{r.ens:>7.2f}"
          f"{100 * (r.raw - r['mean']) / r.raw:>8.1f}%"
          f"{100 * (r.raw - r.ens) / r.raw:>8.1f}%"
          f"{100 * (r['mean'] - r.ens) / r['mean']:>9.1f}%")
A = c.mean()
print("-" * 96)
print(f"{'mean':<12s}{A.raw:>7.2f}{A['mean']:>7.2f}{A.ens:>7.2f}"
      f"{100 * (A.raw - A['mean']) / A.raw:>8.1f}%"
      f"{100 * (A.raw - A.ens) / A.raw:>8.1f}%"
      f"{100 * (A['mean'] - A.ens) / A['mean']:>9.1f}%")
