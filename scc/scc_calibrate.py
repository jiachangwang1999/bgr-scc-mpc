# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

from scc_transform import scc_root, transform_kind, load_transform

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))

_PAIR_ROOT = Path(os.environ.get("PAIR_ROOT", str(DATA)))
PAIRED_DIR = _PAIR_ROOT / "paired_fc"
PAIRED_OBS_DIR = _PAIR_ROOT / "paired"
GSOD_DIR = DATA / "gsod_merged"
SCC_DIR = scc_root()
TRANS_DIR = SCC_DIR / "transforms"
CLIM_DIR = SCC_DIR / "climatology"
PARAM_DIR = SCC_DIR / "scc_params"
OUT_DIR = SCC_DIR / "calibrated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CITIES = [c.strip() for c in os.environ.get(
    "SCC_CITIES",
    "KualaLumpur,Lagos,Mumbai,Guangzhou,Sydney,London,Chicago,Montreal").split(",")
    if c.strip()]

LEAD_DAYS = [int(x) for x in os.environ.get("SCC_LEADS", "1,2,3,4,5,6,7,8,9,10").split(",") if x.strip()]
EVAL_START = "2021-01-01"

EVAL_END = "2024-12-31"

_VALID_FROM_DEFAULT = (pd.Timestamp(EVAL_START)
                       - pd.Timedelta(days=max(LEAD_DAYS) + 3)).strftime("%Y-%m-%d")
VALID_FROM = os.environ.get("SCC_VALID_FROM", _VALID_FROM_DEFAULT)

CLIM_START = "2001-01-01"
CLIM_END = "2017-12-31"

N_ENSEMBLE = 50
N_SAMPLE_FOR_S2 = 500
P_EXTREME = 1.0 - 0.01 / 365.0   # 100-year ARI

def load_obs_transform(city):
    return load_transform(TRANS_DIR / f"{city}_obs.json")

def load_fc_transform(city):
    return load_transform(TRANS_DIR / f"{city}_fc_shared.json")

def load_monthly_clim(city):
    clim = pd.read_csv(CLIM_DIR / f"{city}.csv")
    mu = np.zeros(13)
    sg = np.zeros(13)
    for _, row in clim.iterrows():
        k = int(row['month'])
        mu[k] = row['mu']
        sg[k] = row['sigma']
    return mu, sg

def load_scc_params(city, lead):
    with open(PARAM_DIR / f"{city}_lead{lead}.json") as f:
        return json.load(f)

def to_transformed_threshold(transform, z_c_raw):

    z_c_raw = float(z_c_raw)

    if z_c_raw > -10.0:
        return float(transform.transform(np.array([z_c_raw]))[0])
    else:
        return z_c_raw

def calibrate(city, lead, rng, obs_max):
    tr_fc = load_fc_transform(city)
    tr_obs = load_obs_transform(city)
    mu_o, sigma_o = load_monthly_clim(city)
    scc = load_scc_params(city, lead)

    a, b, c, d, r = scc['a'], scc['b'], scc['c'], scc['d'], scc['r']

    paired = pd.read_csv(PAIRED_DIR / f"{city}.csv",
                         parse_dates=["forecast_date", "valid_date"])
    paired = paired[(paired["valid_date"] >= VALID_FROM) &
                    (paired["valid_date"] <= EVAL_END) &
                    (paired["lead_day"] == lead)].copy()

    n_before = len(paired)
    paired = paired.dropna(subset=["precip_mm"]).reset_index(drop=True)
    if n_before != len(paired):
        pass

    if len(paired) == 0:
        return None, None, None

    fc_raw = paired["precip_mm"].values
    month = paired["valid_date"].dt.month.values
    f_t = tr_fc.transform(fc_raw)

    f_c = to_transformed_threshold(tr_fc, tr_fc.z_c)
    o_c = to_transformed_threshold(tr_obs, tr_obs.z_c)

    mu_f_k = a + b * mu_o[month]
    sigma_f_k = c + d * sigma_o[month]

    p = norm.cdf(f_t, loc=mu_f_k, scale=sigma_f_k)
    extreme = p > P_EXTREME
    if extreme.any():
        f_t[extreme] = norm.ppf(P_EXTREME,
                                loc=mu_f_k[extreme],
                                scale=sigma_f_k[extreme])

    mu_o_k = mu_o[month]
    sigma_o_k = sigma_o[month]
    one_minus_r2 = 1.0 - r * r

    n = len(paired)
    wet = f_t > f_c
    dry = ~wet
    n_dry = int(dry.sum())

    # =========================================================

    # =========================================================
    M_full = N_SAMPLE_FOR_S2
    f_eff = np.empty((n, M_full))
    f_eff[wet, :] = f_t[wet, None]

    if n_dry > 0:
        mu_f_dry = mu_f_k[dry][:, None]
        sig_f_dry = sigma_f_k[dry][:, None]
        Phi_c = norm.cdf(f_c, loc=mu_f_dry, scale=sig_f_dry)
        Phi_c = np.clip(Phi_c, 1e-12, 1.0)
        u = rng.uniform(size=(n_dry, M_full))
        f_eff[dry, :] = norm.ppf(u * Phi_c,
                                 loc=mu_f_dry,
                                 scale=sig_f_dry)

    mu_o_tilde_s3 = (mu_o_k[:, None]
                     + r * (sigma_o_k[:, None] / sigma_f_k[:, None])
                       * (f_eff - mu_f_k[:, None]))
    sigma_o_tilde_s3 = np.sqrt(one_minus_r2) * sigma_o_k[:, None]

    samples = rng.normal(loc=mu_o_tilde_s3, scale=sigma_o_tilde_s3)
    s3_mm_full = tr_obs.inverse_clipped(samples)
    s3_mm_full = np.clip(s3_mm_full, 0.0, obs_max)

    s2_mm = s3_mm_full.mean(axis=1)
    s2_mm = np.clip(s2_mm, 0.0, obs_max)

    s3_mm = s3_mm_full[:, :N_ENSEMBLE]

    s2_df = pd.DataFrame({
        "forecast_date": paired["forecast_date"].values,
        "lead_day": lead,
        "valid_date": paired["valid_date"].values,
        "precip_mm_S2": np.round(s2_mm, 3),
    })

    rows = []
    for i in range(n):
        fd = paired["forecast_date"].iloc[i]
        vd = paired["valid_date"].iloc[i]
        for m in range(N_ENSEMBLE):
            rows.append({
                "forecast_date": fd,
                "lead_day": lead,
                "valid_date": vd,
                "member": m,
                "precip_mm_S3": round(float(s3_mm[i, m]), 3),
            })
    s3_df = pd.DataFrame(rows)

    diag = {
        "n": n,
        "n_dry": n_dry,
        "dry_frac": round(n_dry / n, 4),
        "f_c": round(f_c, 4),
        "o_c": round(o_c, 4),
        "n_extreme": int(extreme.sum()),
        "S2_mean": round(float(s2_mm.mean()), 3),
        "S3_mean": round(float(s3_mm.mean()), 3),
        "S2_vs_S3_gap": round(float(abs(s2_mm.mean() - s3_mm.mean())), 4),
        "S3_max": round(float(s3_mm.max()), 2),
        "S3_at_obsmax_frac": round(
            float((s3_mm >= obs_max - 1e-6).mean()), 5
        ),
        "S3_zero_frac": round(float((s3_mm < 0.1).mean()), 4),
    }

    return s2_df, s3_df, diag

def main():
    rng = np.random.default_rng(42)
    print("=" * 96)
    print(f"Step 3: SCC calibration (strict reproduction, f_c fixed)  "
          f"[transform={transform_kind()}]")
    print(f"Data root: {SCC_DIR}")
    print(f"Evaluation period: {EVAL_START} ~ {EVAL_END}")
    print(f"Calibration output valid_date: {VALID_FROM} ~ {EVAL_END}")
    print(f"S3 output ensemble size: {N_ENSEMBLE}")
    print(f"S2 sample size (for mean): {N_SAMPLE_FOR_S2}")
    print("S2: MC estimate of conditional mean (back-transformed)")
    print("S3: two-stage sampling for dry days (SCC 2d)")
    print("Tail truncation: historical observed max")
    print("=" * 96)

    summary = []

    for city in CITIES:

        gsod = pd.read_csv(GSOD_DIR / f"{city}.csv", parse_dates=["DATE"])
        clim_obs = gsod[(gsod["DATE"] >= CLIM_START) &
                        (gsod["DATE"] <= CLIM_END)]["PRCP_mm"].dropna()
        obs_max = float(clim_obs.max())
        print(f"\n[{city}]  obs_max = {obs_max:.1f} mm "
              f"(GSOD {CLIM_START}~{CLIM_END}, n={len(clim_obs)})")

        for lead in LEAD_DAYS:
            s2, s3, diag = calibrate(city, lead, rng, obs_max)
            if s2 is None:

                continue

            s2.to_csv(OUT_DIR / f"{city}_lead{lead}_S2.csv",
                      index=False, encoding="utf-8-sig")
            s3.to_csv(OUT_DIR / f"{city}_lead{lead}_S3.csv",
                      index=False, encoding="utf-8-sig")

            print(f"  lead={lead}  n={diag['n']:4d}  "
                  f"dry={diag['dry_frac']:.3f}  "
                  f"f_c={diag['f_c']: .3f}  "
                  f"extr={diag['n_extreme']:3d}  "
                  f"S2={diag['S2_mean']:.2f}  "
                  f"S3={diag['S3_mean']:.2f}  "
                  f"gap={diag['S2_vs_S3_gap']:.3f}  "
                  f"max={diag['S3_max']:.1f}  "
                  f"zero={diag['S3_zero_frac']:.3f}")

            row = {
                "city": city,
                "lead_day": lead,
                "obs_max": round(obs_max, 2),
            }
            row.update(diag)
            summary.append(row)

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(SCC_DIR / "step3_summary.csv",
                      index=False, encoding="utf-8-sig")

    print("\n" + "=" * 96)

    print(f"Output: {OUT_DIR}")
    print(f"Summary: {SCC_DIR / 'step3_summary.csv'}")
    print("=" * 96)

if __name__ == "__main__":
    main()
