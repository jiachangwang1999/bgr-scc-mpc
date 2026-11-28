# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
GSOD_DIR = DATA / "gsod_downloads"
OUT_DIR = DATA / "gsod_merged"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mapping = pd.read_csv(Path(os.environ.get(
    "STATION_MAP",
    str(Path(__file__).resolve().parent / "tables" / "city_station_map.csv"))))

summary = []

for _, row in mapping.iterrows():
    city = row["city"]
    station_id = row["station_id"]
    station_nodash = station_id.replace("-", "")

    frames = []
    for year in range(2001, 2026):
        fpath = GSOD_DIR / str(year) / f"{station_nodash}.csv"
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath, low_memory=False)

        if "DATE" not in df.columns or "PRCP" not in df.columns:

            continue

        has_attr = "PRCP_ATTRIBUTES" in df.columns
        if not has_attr:
            pass

        cols = ["DATE", "PRCP"] + (["PRCP_ATTRIBUTES"] if has_attr else [])
        df = df[cols].copy()
        df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
        df["PRCP"] = pd.to_numeric(df["PRCP"], errors="coerce")
        df.loc[df["PRCP"] == 99.99, "PRCP"] = np.nan
        df["PRCP_mm"] = df["PRCP"] * 25.4
        df["PRCP_ATTR"] = (df["PRCP_ATTRIBUTES"].astype(str).str.strip()
                           if has_attr else "")
        df["REPORT_OK"] = df["PRCP_ATTR"] == "G"
        df["year"] = year
        frames.append(df[["DATE", "PRCP_mm", "PRCP_ATTR", "REPORT_OK", "year"]])

    if not frames:

        continue

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("DATE").reset_index(drop=True)

    full_range = pd.date_range("2001-01-01", "2025-12-31", freq="D")
    merged = merged.set_index("DATE").reindex(full_range)
    merged.index.name = "DATE"

    merged["PRCP_ATTR"] = merged["PRCP_ATTR"].fillna("NO_DATA")
    merged["REPORT_OK"] = merged["REPORT_OK"].fillna(False).astype(bool)

    n_total = len(merged)
    n_missing = merged["PRCP_mm"].isna().sum()
    n_wet = (merged["PRCP_mm"] > 0).sum()
    n_ok = int(merged["REPORT_OK"].sum())
    n_i = int((merged["PRCP_ATTR"] == "I").sum())

    out = OUT_DIR / f"{city}.csv"
    merged.reset_index().to_csv(out, index=False, encoding="utf-8-sig")

    summary.append({
        "city": city,
        "station_id": station_id,
        "koppen": row["koppen"],
        "n_days": n_total,
        "n_missing": n_missing,
        "pct_missing": round(n_missing / n_total * 100, 1),
        "n_wet_days": n_wet,
        "n_report_ok": n_ok,
        "pct_report_ok": round(n_ok / n_total * 100, 1),
        "n_attr_I": n_i,
        "pct_attr_I": round(n_i / n_total * 100, 1),
        "first_date": merged.index.min().date(),
        "last_date": merged.index.max().date(),
    })

summ = pd.DataFrame(summary)
summ.to_csv(DATA / "gsod_summary.csv", index=False, encoding="utf-8-sig")

print(summ.to_string(index=False))
