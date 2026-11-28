# -*- coding: utf-8 -*-

import json
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = Path(os.environ.get("MPC_DATA_DIR",
             str(Path(__file__).resolve().parents[1] / "data")))
SRC = D / "tigge_grib"
OUT = D / "tigge_cities"

CITIES = {
    "KualaLumpur": (101.686900, 3.139000),
    "Lagos":       (3.309999, 6.570321),
    "Mumbai":      (72.887203, 19.135014),
    "Guangzhou":   (113.606742, 22.881047),
    "Sydney":      (151.170000, -33.940000),
    "London":      (-0.125893, 51.509679),
    "Chicago":     (-87.754700, 41.875600),
    "Montreal":    (-73.643500, 45.533800),
}
YEARS = range(2018, 2025)
STEPS = [24 * k for k in range(1, 12)]
TOL_MONO = 0.05
MAX_DAY = 800.0

def wrap_dist(lats, lons, lat, lon):
    dlon = np.minimum(np.abs(lons - lon), 360.0 - np.abs(lons - lon))
    return (lats - lat) ** 2 + dlon ** 2

def read_year(path, lat, lon):
    out = defaultdict(dict)
    glat = glon = None
    idx = None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                if ec.codes_get(gid, "shortName") != "tp":
                    continue
                st = int(ec.codes_get(gid, "step"))
                if st not in STEPS:
                    continue
                if idx is None:
                    la = ec.codes_get_array(gid, "latitudes")
                    lo = ec.codes_get_array(gid, "longitudes")
                    idx = int(np.argmin(wrap_dist(la, lo, lat, lon)))
                    glat, glon = float(la[idx]), float(lo[idx])
                v = ec.codes_get_array(gid, "values")
                out[ec.codes_get(gid, "dataDate")][st] = float(v[idx])
            finally:
                ec.codes_release(gid)
    return out, glat, glon

def build(city):
    lon, lat = CITIES[city]
    rows, problems, n_neg, worst = [], [], 0, 0.0
    glat = glon = None
    for y in YEARS:
        p = SRC / city / f"tigge_cf_{y}.grib"
        if not p.is_file():
            problems.append(f"{city} {y}: yearly file missing")
            continue
        yrd, gla, glo = read_year(p, lat, lon)
        glat, glon = gla, glo
        for dnum, per in sorted(yrd.items()):
            if len(per) != len(STEPS):
                problems.append(f"{city} {dnum}: only {len(per)}/{len(STEPS)} steps")
                continue
            vals = [per[s] for s in STEPS]
            for k in range(1, len(vals)):
                d = vals[k] - vals[k - 1]
                if d < -TOL_MONO:
                    n_neg += 1
                    worst = min(worst, d)
            fd = date(int(str(dnum)[:4]), int(str(dnum)[4:6]), int(str(dnum)[6:8]))
            for j in range(1, 11):
                mm = max(vals[j] - vals[j - 1], 0.0)
                if mm > MAX_DAY:
                    problems.append(f"{city} {dnum} lead{j}: {mm:.1f} mm over cap")
                rows.append((fd.isoformat(), j,
                             (fd + timedelta(days=j)).isoformat(), round(mm, 3)))
    return rows, dict(city=city, grid=[glat, glon],
                      days=len(rows) // 10, mono_violations=n_neg,
                      worst_backstep=round(worst, 3), problems=problems)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qc = {}
    for city in CITIES:
        if not (SRC / city).is_dir():
            print(f"[skip] {city}: no GRIB directory under {SRC}")
            continue
        rows, info = build(city)
        if not rows:
            print(f"[skip] {city}: nothing extracted, see problems below")
            for msg in info["problems"]:
                print(f"       {msg}")
            continue

        qc[city] = info
        for msg in info["problems"]:
            print(f"[warn] {msg}")
        pd.DataFrame(rows, columns=["forecast_date", "lead_day", "valid_date", "precip_mm"]) \
            .to_csv(OUT / f"{city}.csv", index=False, encoding="utf-8-sig")
        print(f"[ok]   {city}: {info['days']} forecast days, "
              f"{info['mono_violations']} back-steps "
              f"(worst {info['worst_backstep']:.3f} mm)")

    with open(OUT.parent / "_qc_extract.json", "w", encoding="utf-8") as f:
        json.dump(qc, f, ensure_ascii=False, indent=2)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
