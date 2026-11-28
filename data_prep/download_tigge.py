# -*- coding: utf-8 -*-
"""Download the ECMWF TIGGE control forecast of total precipitation.

One GRIB file is written per city and year:

    data/tigge_grib/<city>/tigge_cf_<year>.grib

Each request asks for a +/-0.5 deg box around the city so that the file stays
small, and for the 24-hour accumulated steps 24 ... 264. The steps are the
cumulative rainfall since the start of the forecast, so the daily rainfall of
forecast day ``j`` is recovered by differencing consecutive steps downstream in
``extract_city_series.py``.

The script is resumable: a file that already ends with the GRIB terminator
``7777`` is skipped, so an interrupted run can simply be restarted.

Credentials are read from the environment, never from the source:

    CDS_API_URL   default https://ecds.ecmwf.int/api
    CDS_API_KEY   required
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import eccodes as ec
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

API_URL = os.environ.get("CDS_API_URL", "https://ecds.ecmwf.int/api")
API_KEY = os.environ.get("CDS_API_KEY", "")
DATASET = "tigge-forecasts"

STEPS = [str(24 * k) for k in range(1, 12)]
YEARS = list(range(2018, 2025))
PAD = 0.5
GRID = "0.125/0.125"

DATA = Path(os.environ.get("MPC_DATA_DIR",
                           str(Path(__file__).resolve().parents[1] / "data")))
ROOT = DATA / "tigge_grib"
LEDGER = ROOT / "_ledger.jsonl"
LOGF = ROOT / "_run.log"
_lock = threading.Lock()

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


def area_of(lon, lat):
    """CDS area request box: north, west, south, east."""
    return [round(lat + PAD, 3), round(lon - PAD, 3),
            round(lat - PAD, 3), round(lon + PAD, 3)]


def say(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    with _lock:
        print(line, flush=True)
        try:
            with open(LOGF, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def ok_grib(p):
    """A complete GRIB file ends with the four bytes 7777."""
    try:
        if not p.is_file() or p.stat().st_size < 512:
            return False
        with open(p, "rb") as f:
            f.seek(-4, 2)
            return f.read(4) == b"7777"
    except OSError:
        return False


def read_steps(path, lat, lon, steps):
    """Return {(dataDate, step): tp at the grid point closest to the city}."""
    out = {}
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                if ec.codes_get(gid, "shortName") != "tp":
                    continue
                st = int(ec.codes_get(gid, "step"))
                if st not in steps:
                    continue
                dd = int(ec.codes_get(gid, "dataDate"))
                la = ec.codes_get_array(gid, "latitudes")
                lo = ec.codes_get_array(gid, "longitudes")
                va = ec.codes_get_array(gid, "values")
                dlon = np.minimum(np.abs(lo - lon), 360.0 - np.abs(lo - lon))
                i = int(np.argmin((la - lat) ** 2 + dlon ** 2))
                out[(dd, st)] = float(va[i])
            finally:
                ec.codes_release(gid)
    return out


def one(client, city, year):
    out = ROOT / city / f"tigge_cf_{year}.grib"
    if ok_grib(out):
        return ("skip", city, year, 0.0, 0.0, "")

    out.parent.mkdir(parents=True, exist_ok=True)
    lon, lat = CITIES[city]
    req = {
        "origin": "ecmwf",
        "year": str(year),
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": "00:00",
        "level_type": "single_level",
        "variable": ["total_precipitation"],
        "forecast_type": "control_forecast",
        "leadtime_hour": STEPS,
        "data_format": "grib",
        "grid": GRID,
        "area": area_of(lon, lat),
    }

    tmp = out.with_suffix(".grib.dl")
    if tmp.exists():
        tmp.unlink()

    t0 = time.time()
    try:
        client.retrieve(DATASET, req).download(str(tmp))
        if not ok_grib(tmp):
            raise ValueError("incomplete download (no 7777 terminator)")

        got = read_steps(tmp, lat, lon, {int(s) for s in STEPS})
        per_day = {}
        for (dd, st) in got:
            per_day.setdefault(dd, set()).add(st)
        short = [dd for dd, s in per_day.items() if len(s) != len(STEPS)]
        if short:
            raise ValueError(f"{len(short)} days have an incomplete step ladder")

        tmp.replace(out)
        dt = time.time() - t0
        rec = dict(city=city, year=year, result="ok",
                   mb=round(out.stat().st_size / 1e6, 3), sec=round(dt, 1),
                   n_days=len(per_day),
                   ts=datetime.now(timezone.utc).isoformat())
        with _lock, open(LEDGER, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return ("ok", city, year, rec["mb"], dt, "")
    except Exception as e:                                   # noqa: BLE001
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return ("fail", city, year, 0.0, time.time() - t0,
                f"{type(e).__name__}: {str(e)[:140]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", default=",".join(CITIES))
    ap.add_argument("--years", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--status", action="store_true",
                    help="only report which files are already complete")
    a = ap.parse_args()

    cities = [c.strip() for c in a.cities.split(",") if c.strip()]
    years = [int(x) for x in a.years.split(",")] if a.years else YEARS
    bad = [c for c in cities if c not in CITIES]
    if bad:
        print(f"unknown cities: {', '.join(bad)}")
        print(f"available: {', '.join(CITIES)}")
        return 2

    if a.status:
        for c in cities:
            k = sum(1 for y in years if ok_grib(ROOT / c / f"tigge_cf_{y}.grib"))
            print(f"  {c:<12s}{k:3d}/{len(years)}")
        return 0

    if not API_KEY:
        print("CDS_API_KEY is not set. Export your ECMWF CDS key first.")
        return 2

    ROOT.mkdir(parents=True, exist_ok=True)
    tasks = [(c, y) for c in cities for y in years]
    say(f"{len(tasks)} tasks ({len(cities)} cities x {len(years)} years, "
        f"steps {STEPS[0]}-{STEPS[-1]} h, grid {GRID}, area +/-{PAD} deg), "
        f"{a.workers} workers")

    import cdsapi
    client = cdsapi.Client(url=API_URL, key=API_KEY, quiet=True,
                           timeout=2400, retry_max=20, sleep_max=120)

    done = fail = skip = 0
    t_all = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, client, c, y): (c, y) for c, y in tasks}
        for fu in as_completed(futs):
            c, y = futs[fu]
            r = fu.result()
            if r[0] == "ok":
                done += 1
                say(f"ok   {c} {y}  {r[3]:.2f} MB / {r[4]:.0f}s   "
                    f"[{done + skip}/{len(tasks)}]")
            elif r[0] == "skip":
                skip += 1
            else:
                fail += 1
                say(f"fail {c} {y}  {r[5]}")
            n = done + skip
            if n and n % 8 == 0:
                el = (time.time() - t_all) / 60
                rest = el / n * (len(tasks) - n)
                say(f"--- {n}/{len(tasks)}, {fail} failed, {el:.1f} min elapsed, "
                    f"{rest:.1f} min left")

    say(f"done: ok {done}, skipped {skip}, failed {fail}, "
        f"total {(time.time() - t_all) / 60:.1f} min")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
