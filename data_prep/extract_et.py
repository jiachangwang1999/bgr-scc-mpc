# -*- coding: utf-8 -*-

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ET_DIR = Path(os.environ.get("LU_ET_DIR",
                      str(Path(__file__).resolve().parents[1] / "data" / "et_raw")))
OUT_DIR = Path(os.environ.get("MPC_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "et"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIM_YEARS = range(1980, 2018)

CITIES = {
    "KualaLumpur": (101.686900, 3.139000),
    "Lagos":       (3.309999, 6.570321),
    "Mumbai":      (72.887203, 19.135014),
    "Guangzhou":   (113.606742, 22.881047),
    # Sydney: city-centre point used in Figure 2. The airport point lies closer
    # to an inland grid cell 34 km south-west, whose annual cycle differs by up
    # to 0.54 mm/d; this point selects the cell 26 km north that the paper uses.
    "Sydney":      (151.072900, -33.854000),
    "London":      (-0.125893, 51.509679),
    "Chicago":     (-87.754700, 41.875600),
    "Montreal":    (-73.643500, 45.533800),
}

DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

def find_nearest_land(E, lons, lats, lon, lat, max_dist_deg=5.0):

    lon_mask = np.abs(lons - lon) < max_dist_deg
    lat_mask = np.abs(lats - lat) < max_dist_deg
    sub_lons = lons[lon_mask]
    sub_lats = lats[lat_mask]
    if len(sub_lons) == 0 or len(sub_lats) == 0:
        return None

    LON, LAT = np.meshgrid(sub_lons, sub_lats, indexing="xy")
    dist = np.sqrt(((LON - lon) * np.cos(np.radians(lat))) ** 2
                   + (LAT - lat) ** 2)

    sub_E_mean = E.sel(longitude=sub_lons, latitude=sub_lats).mean(dim="time").values
    valid_mask = ~np.isnan(sub_E_mean)
    if not valid_mask.any():
        return None

    dist_masked = np.where(valid_mask, dist, np.inf)
    idx = np.unravel_index(np.argmin(dist_masked), dist_masked.shape)
    return float(sub_lons[idx[1]]), float(sub_lats[idx[0]]), float(dist_masked[idx])

def main():
    print("=" * 78)
    print("Monthly reference evapotranspiration from REA monthly means")
    print(f"  raw : {ET_DIR}")
    print(f"  out : {OUT_DIR / 'city_monthly_et.csv'}")
    print("=" * 78)

    ref_path = ET_DIR / f"REA_{CLIM_YEARS.start}_mon.nc"
    ds_ref = xr.open_dataset(ref_path, decode_times=False)
    lons = ds_ref["longitude"].values
    lats = ds_ref["latitude"].values
    E_ref = ds_ref["E"]
    ds_ref.close()

    city_grid = {}
    for city, (lon, lat) in CITIES.items():
        result = find_nearest_land(E_ref, lons, lats, lon, lat)
        if result is None:
            print(f"[warn] {city}: no valid land grid point within 5 deg")
            continue
        land_lon, land_lat, dist = result
        dist_km = dist * 111.0
        city_grid[city] = (land_lon, land_lat)
        print(f"  {city:<12s} -> ({land_lon:.3f}, {land_lat:.3f})  "
              f"{dist_km:.1f} km away")

    accum = {city: np.zeros(12) for city in city_grid}
    count = {city: 0 for city in city_grid}

    for year in CLIM_YEARS:
        fpath = ET_DIR / f"REA_{year}_mon.nc"
        if not fpath.exists():
            print(f"[warn] missing {fpath.name}, skipped")
            continue

        ds = xr.open_dataset(fpath, decode_times=False)
        E = ds["E"]

        for city, (land_lon, land_lat) in city_grid.items():
            sub = E.sel(longitude=land_lon, latitude=land_lat,
                        method="nearest").values.squeeze()
            if sub.shape[0] != 12 or np.isnan(sub).any():
                continue
            et_daily = sub / DAYS_IN_MONTH
            accum[city] += et_daily
            count[city] += 1

        ds.close()

    rows = []
    for city in city_grid:
        if count[city] == 0:
            print(f"[warn] {city}: no complete year, skipped")
            continue
        et_monthly = accum[city] / count[city]
        for m in range(12):
            rows.append({
                "city": city,
                "month": m + 1,
                "ET_mm_per_day": round(float(et_monthly[m]), 4),
            })

    df = pd.DataFrame(rows)
    out = OUT_DIR / "city_monthly_et.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    pivot = df.pivot(index="city", columns="month", values="ET_mm_per_day")
    print(pivot.round(3).to_string())

if __name__ == "__main__":
    main()
