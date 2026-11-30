# -*- coding: utf-8 -*-

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summary_io import load_summary

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures_out"
try:
    OUT.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

CITIES = ["Sydney", "KualaLumpur", "Lagos", "Mumbai",
          "Guangzhou", "Chicago", "Montreal", "London"]
LAT = {"Sydney": -33.87, "KualaLumpur": 3.14, "Lagos": 6.52, "Mumbai": 19.09,
       "Guangzhou": 23.13, "Chicago": 41.88, "Montreal": 45.53, "London": 51.51}
order = sorted(CITIES, key=lambda c: LAT[c])

VALS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

GRID = [(a, 1.0) for a in VALS] + [(1.0, b) for b in VALS[1:]]
GRID = sorted(set(GRID), key=lambda t: t[0] / t[1])
assert len(GRID) == 17, len(GRID)

def tag(x):

    return f"{x:g}".replace(".", "")

def dirname(a, b):
    if a == 1.0 and b == 1.0:
        return DATA / "mpc_results_paper"
    return DATA / f"mpc_results_ab_a{tag(a)}b{tag(b)}"

rows = []
MISS = []
for a, b in GRID:
    for c in order:
        p = dirname(a, b) / "summary.csv"
        if not p.exists():
            MISS.append((a, b, c)); continue
        try:
            s = load_summary(p, city=c)
        except ValueError:
            MISS.append((a, b, c)); continue
        d = dict(city=c, alpha=a, beta=b, ratio=a / b)
        for arm, nm in (("S0", "RB"), ("S1", "RAW"), ("S2", "MEAN"),
                        ("S3", "DIS"), ("S4", "PF")):
            O = float(s.loc[arm, "sum_O"])
            I = float(s.loc[arm, "sum_I_r"])
            B = float(s.loc[arm, "sum_B"])

            Cst = a * O + b * I
            assert abs(Cst + B) < 0.1, f"{c} a{a}b{b} {nm}: alpha*sumO + beta*sumI_r != -sumB"
            d["C_" + nm] = Cst
        rows.append(d)

df = pd.DataFrame(rows)

df["MPC_pp"] = (df.C_RB - df.C_RAW) / df.C_RB * 100.0
df["SCC_pp"] = (df.C_RAW - df.C_DIS) / df.C_RB * 100.0
df["MEAN_pp"] = (df.C_RAW - df.C_MEAN) / df.C_RB * 100.0
df["TOTAL_pp"] = (df.C_RB - df.C_DIS) / df.C_RB * 100.0
df["PF_pp"] = (df.C_RB - df.C_PF) / df.C_RB * 100.0
df["closed"] = (df.TOTAL_pp - df.MPC_pp - df.SCC_pp).abs()

eq = df.groupby(["ratio", "alpha", "beta"], as_index=False)[
    ["MPC_pp", "SCC_pp", "MEAN_pp", "TOTAL_pp", "PF_pp"]].mean()

pd.set_option("display.width", 200)

print(eq[["ratio", "alpha", "beta", "MPC_pp", "SCC_pp", "TOTAL_pp"]].round(2).to_string(index=False))

df.round(3).to_csv(OUT / "ab_scan_long.csv", index=False, encoding="utf-8-sig")
eq.round(3).to_csv(OUT / "ab_scan_mean.csv", index=False, encoding="utf-8-sig")

print(df.pivot(index="city", columns="ratio", values="MPC_pp").loc[order].round(1).to_string())

print(df.pivot(index="city", columns="ratio", values="SCC_pp").loc[order].round(1).to_string())
