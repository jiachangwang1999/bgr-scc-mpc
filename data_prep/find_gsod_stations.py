# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
CITY_CSV = DATA / "candidate_cities.csv"
ISD_CSV = DATA / "isd-history.csv"
OUT_CSV = DATA / "gsod_candidates.csv"
MAX_DIST_KM = 50.0
TOP_N = 3

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

def load_stations(path):
    df = pd.read_csv(path, low_memory=False, encoding="latin-1")
    df.columns = [c.strip().upper() for c in df.columns]

    rename_map = {
        "STATION NAME": "station_name",
        "LAT": "lat",
        "LON": "lon",
        "CTRY": "country_code",
        "ELEV(M)": "elev_m",
        "BEGIN": "begin",
        "END": "end",
    }
    df = df.rename(columns=rename_map)

    required = ["USAF", "WBAN", "station_name", "lat", "lon", "begin", "end"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"isd-history.csv missing fields: {missing}, actual columns: {list(df.columns)}")

    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])

    df["station_id"] = (
        df["USAF"].astype(str).str.strip() + "-" + df["WBAN"].astype(str).str.strip()
    )

    df["begin"] = pd.to_datetime(df["begin"].astype(str), format="%Y%m%d", errors="coerce")
    df["end"]   = pd.to_datetime(df["end"].astype(str),   format="%Y%m%d", errors="coerce")

    return df

def main():
    cities = pd.read_csv(CITY_CSV)
    stations = load_stations(ISD_CSV)

    rows = []
    for _, city in cities.iterrows():
        d = haversine(
            city["lat"], city["lon"],
            stations["lat"].values, stations["lon"].values
        )
        stations["dist_km"] = d
        near = stations[stations["dist_km"] <= MAX_DIST_KM].sort_values("dist_km")

        if len(near) == 0:
            rows.append({
                "city": city["name"], "country": city["country"],
                "koppen": city["koppen"],
                "city_lon": city["lon"], "city_lat": city["lat"],
                "n_stations_50km": 0, "rank": None,
                "station_id": None, "station_name": None,
                "dist_km": None, "begin": None, "end": None,
                "country_code": None,
            })

            continue

        top = near.head(TOP_N)

        for i, (_, s) in enumerate(top.iterrows()):
            b = s["begin"].date() if pd.notna(s["begin"]) else "?"
            e = s["end"].date() if pd.notna(s["end"]) else "?"
            print(f"  {i+1}. {s['station_id']:>15s}  {str(s['station_name'])[:40]:<40s} "
                  f"{s['dist_km']:6.1f} km  {b} ~ {e}")
            rows.append({
                "city": city["name"], "country": city["country"],
                "koppen": city["koppen"],
                "city_lon": city["lon"], "city_lat": city["lat"],
                "n_stations_50km": len(near), "rank": i + 1,
                "station_id": s["station_id"],
                "station_name": s["station_name"],
                "dist_km": round(s["dist_km"], 1),
                "begin": b, "end": e,
                "country_code": s.get("country_code"),
            })
        print()

    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()
