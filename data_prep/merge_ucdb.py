# -*- coding: utf-8 -*-
import os
import sqlite3
import pandas as pd
from pathlib import Path
from pyproj import Transformer

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
GPKG = DATA / "GHS_UCDB_GLOBE_R2024A_V1_2" / "GHS_UCDB_GLOBE_R2024A.gpkg"
OUT = DATA / "ucdb_global_merged.csv"

if not GPKG.exists():

    for p in (DATA / "GHS_UCDB_GLOBE_R2024A_V1_2").iterdir():
        print(" ", p.name)
    raise SystemExit

TABLE_CENTROIDS = "UC_centroids"
TABLE_GENERAL = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"

transformer = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)

con = sqlite3.connect(str(GPKG))

cen = pd.read_sql_query(
    f"SELECT ID_UC_G0, GC_UCC_LON_2025 AS x_moll, GC_UCC_LAT_2025 AS y_moll "
    f"FROM {TABLE_CENTROIDS}",
    con
)
gen = pd.read_sql_query(
    f"SELECT ID_UC_G0, GC_UCN_MAI_2025 AS name, "
    f"GC_CNT_GAD_2025 AS country, GC_POP_TOT_2025 AS population "
    f"FROM {TABLE_GENERAL}",
    con
)
con.close()

df = gen.merge(cen, on="ID_UC_G0", how="inner")

lon, lat = transformer.transform(df["x_moll"].values, df["y_moll"].values)
df["lon"] = lon
df["lat"] = lat
df = df.drop(columns=["x_moll", "y_moll"])
df = df.dropna(subset=["lon", "lat", "population"])

df.to_csv(OUT, index=False, encoding="utf-8-sig")

print(df.head(10))
