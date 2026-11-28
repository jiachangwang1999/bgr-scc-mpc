# -*- coding: utf-8 -*-

import os
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
CITIES = ["KualaLumpur", "Lagos", "Mumbai", "Guangzhou",
          "Sydney", "London", "Chicago", "Montreal"]

_SCC_ROOT = Path(os.environ.get("SCC_ROOT", DATA / "scc"))
_PAIR_ROOT = Path(os.environ.get("PAIR_ROOT", DATA))
LEADS = ([int(x) for x in os.environ["SCC_LEADS"].split(",") if x.strip()]
         if os.environ.get("SCC_LEADS") else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
EV_S = pd.Timestamp("2021-01-01")
EV_E = pd.Timestamp(os.environ.get("MPC_EVAL_END", "2024-12-28"))
CLIM_S, CLIM_E = "2001-01-01", "2017-12-31"
WET = 0.2
OUT_CSV = _SCC_ROOT / "crps_by_cell.csv"
RUN_RELIABILITY = True

_HAS_SHUF = (_SCC_ROOT / "calibrated_shuffled").is_dir()
if not _HAS_SHUF:
    pass

# ==================== CRPS ====================

def crps_ens(ens, obs, fair=False):

    N = ens.shape[1]
    e1 = np.abs(ens - obs[:, None]).mean(axis=1)
    xs = np.sort(ens, axis=1)
    j = np.arange(1, N + 1)
    den = N * (N - 1) if fair else N * N
    e2 = 2.0 * np.sum((2 * j - N - 1) * xs, axis=1) / den
    return e1 - 0.5 * e2

def load_obs(city):
    g = pd.read_csv(DATA / "gsod_merged" / f"{city}.csv", parse_dates=["DATE"])
    return g.set_index("DATE")["PRCP_mm"].sort_index()

def load_det(path, col):
    d = pd.read_csv(path, parse_dates=["valid_date"])
    return dict(zip(d["valid_date"], d[col].astype(float)))

def load_ens(path, col="precip_mm_S3"):
    d = pd.read_csv(path, parse_dates=["valid_date"]).sort_values(["valid_date", "member"])
    return {vd: sub[col].values.astype(np.float64)
            for vd, sub in d.groupby("valid_date", sort=False)}

def evaluate():
    rows, wet_rows = [], []
    for city in CITIES:
        obs_all = load_obs(city)
        clim = obs_all.loc[CLIM_S:CLIM_E].dropna().groupby(lambda t: t.month).mean().to_dict()
        tig = pd.read_csv(_PAIR_ROOT / "tigge_cities" / f"{city}.csv",
                          parse_dates=["valid_date"])
        s1_all = {k: dict(zip(sub["valid_date"], sub["precip_mm"].astype(float)))
                  for k, sub in tig.groupby("lead_day")}

        for lead in LEADS:
            s2 = load_det(_SCC_ROOT / "calibrated" / f"{city}_lead{lead}_S2.csv", "precip_mm_S2")
            s3 = load_ens(_SCC_ROOT / "calibrated" / f"{city}_lead{lead}_S3.csv")
            if _HAS_SHUF:
                s3s = load_ens(_SCC_ROOT / "calibrated_shuffled"
                               / f"{city}_lead{lead}_S3.csv")
            else:
                s3s = dict(s3)

            vd = set(s1_all.get(lead, {})) & set(s2) & set(s3) & set(s3s)
            vd = [d for d in sorted(vd) if EV_S <= d <= EV_E and not pd.isna(obs_all.get(d, np.nan))]
            if not vd:
                continue
            idx = pd.DatetimeIndex(vd)
            y = obs_all.reindex(idx).values.astype(float)
            M = len(vd)

            ens3 = np.stack([s3[d] for d in idx])
            ens3s = np.stack([s3s[d] for d in idx])
            x_s0 = np.array([clim.get(d.month, 0.0) for d in idx])
            x_s1 = np.array([s1_all[lead][d] for d in idx])
            x_s2 = np.array([s2[d] for d in idx])

            c_s0, c_s1, c_s2 = np.abs(x_s0 - y), np.abs(x_s1 - y), np.abs(x_s2 - y)
            c_s3, c_s3f = crps_ens(ens3, y), crps_ens(ens3, y, fair=True)
            c_s3s = crps_ens(ens3s, y)

            rows.append(dict(city=city, lead=lead, n=M, obs_mean=y.mean(),
                             S0=c_s0.mean(), S1=c_s1.mean(), S2=c_s2.mean(),
                             S3=c_s3.mean(), S3_fair=c_s3f.mean(), S3s=c_s3s.mean(), S4=0.0))
            wet = y > WET
            if wet.sum() >= 10:
                wet_rows.append(dict(city=city, lead=lead,
                                     n_wet=int(wet.sum()), n_dry=int((~wet).sum()),
                                     S1=c_s1[wet].mean(), S2=c_s2[wet].mean(), S3=c_s3[wet].mean(),
                                     S1_dry=c_s1[~wet].mean(), S2_dry=c_s2[~wet].mean(),
                                     S3_dry=c_s3[~wet].mean()))
    return pd.DataFrame(rows), pd.DataFrame(wet_rows)

def report(df, wd):
    print("=" * 108)

    print("=" * 108)

    for _, r in df.iterrows():
        ss = 1 - r.S3 / r.S1 if r.S1 > 0 else np.nan
        print(f"  {r.city:<11s}{int(r.lead):5d}{int(r.n):6d}{r.obs_mean:9.2f}{r.S0:8.3f}"
              f"{r.S1:9.3f}{r.S2:8.3f}{r.S3:8.3f}{r.S3_fair:9.3f}{r.S3s:8.3f}   {ss:10.1%}")

    print()
    print("=" * 108)

    print("=" * 108)

    print()
    print("=" * 108)

    print("=" * 108)

    agg = df.groupby("city")[["n", "S0", "S1", "S2", "S3"]].mean()
    for c in CITIES:
        r = agg.loc[c]
        ss = 1 - r.S3 / r.S1
        flag = "ok" if ss > 0.02 else ("fail" if ss < -0.02 else "~")
        print(f"  {c:<11s}{int(r.n):6d}{r.S0:9.3f}{r.S1:9.3f}{r.S2:9.3f}{r.S3:9.3f}"
              f"{r.S3/r.S1:9.3f}{ss:9.1%}{r.S2/r.S1:9.3f}   {flag:>4s}")

    print()
    print("=" * 108)

    print("=" * 108)

    for lead in LEADS:
        s = df[df.lead == lead]
        print(f"  {lead:<6d}{int(s.n.mean()):7d}{s.S0.mean():9.3f}{s.S1.mean():9.3f}"
              f"{s.S2.mean():9.3f}{s.S3.mean():9.3f}{1-s.S3.mean()/s.S1.mean():11.1%}")

    print()
    print("=" * 108)

    print("=" * 108)
    if len(wd):
        w = wd.groupby("city")[["n_wet", "n_dry", "S1", "S2", "S3",
                                "S1_dry", "S2_dry", "S3_dry"]].mean()

        for c in CITIES:
            if c not in w.index:
                continue
            r = w.loc[c]
            print(f"  {c:<11s}{r.n_wet:6.0f}{r.n_dry:6.0f} | {r.S1:8.2f}{r.S3:8.2f}"
                  f"{r.S3/r.S1:9.3f} | {r.S1_dry:8.3f}{r.S3_dry:8.3f}{r.S3_dry/r.S1_dry:9.3f}")

def reliability():
    print()
    print("=" * 108)

    print("=" * 108)

    devs = []
    for city in CITIES:
        g = pd.read_csv(DATA / "gsod_merged" / f"{city}.csv",
                        parse_dates=["DATE"]).set_index("DATE")["PRCP_mm"]
        for lead in LEADS:
            d = pd.read_csv(_SCC_ROOT / "calibrated" / f"{city}_lead{lead}_S3.csv",
                            parse_dates=["valid_date"])
            d = d[(d.valid_date >= EV_S) & (d.valid_date <= EV_E)].sort_values(
                ["valid_date", "member"])
            ens, ys = [], []
            for vd, sub in d.groupby("valid_date", sort=True):
                y = g.get(vd, np.nan)
                if pd.isna(y):
                    continue
                ens.append(sub["precip_mm_S3"].values.astype(float))
                ys.append(y)
            if not ens:
                continue
            E, y = np.stack(ens), np.array(ys)
            sd = E.std(axis=1, ddof=1)
            err = np.abs(E.mean(1) - y)
            pit = (E <= y[:, None]).sum(axis=1) / E.shape[1]
            cov = ((E.min(1) <= y) & (y <= E.max(1))).mean()
            print(f"  {city:<11s}{lead:5d}{len(y):6d}{sd.mean():10.3f}{err.mean():11.3f}"
                  f"{sd.mean()/err.mean():9.2f}{cov:9.3f}{abs(pit.mean()-0.5):9.3f}"
                  f"{(E.max(1) <= 0).mean()*100:9.1f}")
            devs.append(abs(pit.mean() - 0.5))

def main():
    df, wd = evaluate()
    report(df, wd)
    if RUN_RELIABILITY:
        reliability()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()
