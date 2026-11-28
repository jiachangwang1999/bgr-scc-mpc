# -*- coding: utf-8 -*-
import os
import rasterio
import pandas as pd
from pathlib import Path
from collections import Counter

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
TIF = Path(os.environ.get("KOPPEN_TIF", str(DATA / "koppen_geiger_0p01.tif")))
IN_CSV = DATA / "ucdb_global_merged.csv"
OUT_CSV = DATA / "ucdb_global_with_koppen.csv"

LEGEND = {
    1:"Af",2:"Am",3:"Aw",
    4:"BWh",5:"BWk",6:"BSh",7:"BSk",
    8:"Csa",9:"Csb",10:"Csc",
    11:"Cwa",12:"Cwb",13:"Cwc",
    14:"Cfa",15:"Cfb",16:"Cfc",
    17:"Dsa",18:"Dsb",19:"Dsc",20:"Dsd",
    21:"Dwa",22:"Dwb",23:"Dwc",24:"Dwd",
    25:"Dfa",26:"Dfb",27:"Dfc",28:"Dfd",
    29:"ET",30:"EF",
}
GROUP = {"A":"Tropical","B":"Arid","C":"Temperate","D":"Continental","E":"Polar"}

def koppen_group(code):
    if not code or code == "NoData":
        return "NoData"
    return GROUP.get(code[0], "Unknown")

def get_koppen(src, lon, lat, nodata, res=0.01):
    offsets = [(-res,-res),(-res,0),(-res,res),
               (0,-res),(0,0),(0,res),
               (res,-res),(res,0),(res,res)]
    vals = []
    for dx, dy in offsets:
        v = next(src.sample([(lon+dx, lat+dy)]))[0]
        if v != nodata and int(v) in LEGEND:
            vals.append(int(v))
    if not vals:
        return "NoData"
    most = Counter(vals).most_common(1)[0][0]
    return LEGEND[most]

cities = pd.read_csv(IN_CSV)

with rasterio.open(TIF) as src:
    nodata = src.nodata
    cities["koppen"] = cities.apply(
        lambda r: get_koppen(src, r["lon"], r["lat"], nodata), axis=1
    )

cities["group"] = cities["koppen"].apply(koppen_group)
cities.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print(cities["group"].value_counts())

print(cities["koppen"].value_counts().head(20))
