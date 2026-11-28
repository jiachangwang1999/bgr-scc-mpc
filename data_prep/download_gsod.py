# -*- coding: utf-8 -*-

import os
import pandas as pd
import requests
from pathlib import Path

STATION_CSV = Path(os.environ.get(
    "STATION_MAP",
    str(Path(__file__).resolve().parent / "tables" / "city_station_map.csv")))
OUTPUT_DIR = Path(os.environ.get("MPC_DATA_DIR",
    str(Path(__file__).resolve().parents[1] / "data"))) / "gsod_downloads"
START_YEAR = 2001
END_YEAR = 2025
BASE_URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stations_df = pd.read_csv(STATION_CSV)
    station_ids = stations_df["station_id"].unique()

    for station_id in station_ids:

        station_nodash = station_id.replace("-", "")
        for year in range(START_YEAR, END_YEAR + 1):
            filename = f"{station_nodash}.csv"

            year_dir = OUTPUT_DIR / str(year)
            year_dir.mkdir(parents=True, exist_ok=True)
            filepath = year_dir / filename

            if filepath.exists():

                continue

            url = f"{BASE_URL}/{year}/{filename}"
            try:
                r = requests.get(url, timeout=60, stream=True)
                if r.status_code == 200:
                    with open(filepath, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)

                elif r.status_code == 404:
                    pass                      # no file for that station and year
                else:
                    print(f"  [warn] {url}: HTTP {r.status_code}")
            except requests.exceptions.RequestException as e:
                print(f"  [warn] {url}: {type(e).__name__}")

if __name__ == "__main__":
    main()
