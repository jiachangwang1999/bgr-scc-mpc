# -*- coding: utf-8 -*-

import pandas as pd

from mpc_config import DATA_DIR

ET_CSV = DATA_DIR / "et" / "city_monthly_et.csv"

class ETLookup:
    def __init__(self, csv_path=ET_CSV):
        df = pd.read_csv(csv_path)

        self.table = {}
        for _, row in df.iterrows():
            key = (row["city"], int(row["month"]))
            self.table[key] = float(row["ET_mm_per_day"])
        self.cities = df["city"].unique().tolist()

    def get(self, city, month):

        return self.table.get((city, int(month)), None)

    def get_array(self, city, months):

        import numpy as np
        months = np.asarray(months, dtype=int)
        return np.array([self.table.get((city, int(m)), np.nan) for m in months])

if __name__ == "__main__":
    et = ETLookup()
    for city in et.cities:
        vals = [et.get(city, m) for m in range(1, 13)]
        print(f"{city:<14s} " + " ".join(f"{v:>5.2f}" for v in vals))
