# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summary_io import load_summary

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
OUT = Path(__file__).resolve().parents[1] / "figures_out" / "hscan_cost.csv"
try:
    OUT.parent.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
CITIES = ["Sydney", "KualaLumpur", "Lagos", "Mumbai",
          "Guangzhou", "Chicago", "Montreal", "London"]
HS = list(range(1, 11))

rows = []
for H in HS:
    for c in CITIES:
        p = DATA / f"mpc_results_h{H}" / "summary.csv"
        if not p.exists():
            continue
        try:
            s = load_summary(p, city=c)
        except ValueError:
            continue
        rows.append(dict(city=c, H=H,
                         RB=round(-float(s.loc["S0", "sum_B"]), 2),
                         PF=round(-float(s.loc["S4", "sum_B"]), 2),
                         RAW=round(-float(s.loc["S1", "sum_B"]), 2)))
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False, encoding="utf-8-sig")

print()

for H in HS:
    s = df[df.H == H]
    if s.empty:
        continue
    r_raw = ((s.RB - s.RAW) / s.RB * 100).mean()
    r_pf = ((s.RB - s.PF) / s.RB * 100).mean()
    print(f"{H:>3d}{r_raw:>9.1f}{r_pf:>9.1f}{r_pf - r_raw:>12.1f}")
