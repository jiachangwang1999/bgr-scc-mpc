# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = Path(os.environ.get("MPC_DATA_DIR",
             str(Path(__file__).resolve().parents[1] / "data")))
ROOT = D
ROOT.mkdir(parents=True, exist_ok=True)
GSOD = D / "gsod_merged"
CITIES = ["KualaLumpur", "Lagos", "Mumbai", "Guangzhou",
          "Sydney", "London", "Chicago", "Montreal"]
EV_FROM, EV_TO = "2021-01-01", "2024-12-21"

def main():
    rep = []
    for c in CITIES:
        fc = pd.read_csv(ROOT / "tigge_cities" / f"{c}.csv",
                         parse_dates=["forecast_date", "valid_date"])
        obs = pd.read_csv(GSOD / f"{c}.csv", parse_dates=["DATE"])
        obs = obs.rename(columns={"DATE": "valid_date", "PRCP_mm": "obs_mm"})
        obs = obs[[x for x in ("valid_date", "obs_mm", "REPORT_OK", "PRCP_ATTR")
                   if x in obs.columns]]
        full = fc.merge(obs, on="valid_date", how="left")
        paired = full.dropna(subset=["precip_mm", "obs_mm"])

        for sub, df in (("paired", paired), ("paired_fc", full)):
            (ROOT / sub).mkdir(parents=True, exist_ok=True)
            df.to_csv(ROOT / sub / f"{c}.csv", index=False, encoding="utf-8-sig")

        s = full[full.lead_day == 1]
        ev = s.valid_date.between(pd.Timestamp(EV_FROM), pd.Timestamp(EV_TO))
        mm = ev.to_numpy() & s.obs_mm.notna().to_numpy()
        r = float(np.corrcoef(s.precip_mm[mm], s.obs_mm[mm])[0, 1])
        mae = float(np.abs(s.precip_mm[mm] - s.obs_mm[mm]).mean())
        obs_yr = float(s.obs_mm[mm].sum() / (mm.sum() / 365))
        fc_yr = float(s.precip_mm[mm].sum() / (mm.sum() / 365))
        rep.append(dict(city=c, n_rows=len(full), n_paired=len(paired),
                        n_days=int(full.forecast_date.nunique()),
                        obs_missing=int(full.obs_mm.isna().sum()),
                        r_lead1=round(r, 4), mae_lead1=round(mae, 3),
                        obs_yr=round(obs_yr), fc_yr=round(fc_yr),
                        ratio=round(obs_yr / fc_yr, 3)))

    pd.DataFrame(rep).to_csv(ROOT / "build_report.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()
