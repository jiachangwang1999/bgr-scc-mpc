# -*- coding: utf-8 -*-

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import fit_legend
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SER = ROOT / "figures_out"
OUT = ROOT / "figures_out"
try:
    OUT.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
CRPS_CSV = ROOT / "figures_out" / "crps_h10.csv"

CITIES = ["Sydney", "KualaLumpur", "Lagos", "Mumbai",
          "Guangzhou", "Chicago", "Montreal", "London"]
LAT = {"Sydney": -33.87, "KualaLumpur": 3.14, "Lagos": 6.52, "Mumbai": 19.09,
       "Guangzhou": 23.13, "Chicago": 41.88, "Montreal": 45.53, "London": 51.51}
order = sorted(CITIES, key=lambda c: LAT[c])

SS_LIST = [100, 120, 140, 160, 180, 200]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 17.5,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#4A4A4A",
    "axes.labelcolor": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

COL = {"RB": "#7A7A7A", "RAW": "#3E8E5A", "MEAN": "#E8A33D",
       "DIS": "#C0392B", "PF": "#2E6FB0"}
LS = {"RB": "-", "RAW": (0, (6.0, 2.2)), "MEAN": (0, (3.5, 1.8)),
      "DIS": "-", "PF": (0, (3.0, 1.5, 0.7, 1.5))}
MK = {"RB": None, "RAW": "s", "MEAN": "^", "DIS": "o", "PF": "o"}
MFC = {"RB": "white", "RAW": "white", "MEAN": "white", "DIS": None, "PF": "white"}
LABEL = {"RB": "RB", "RAW": "RAW", "MEAN": "CALIBRATED MEAN",
         "DIS": "CALIBRATED", "PF": "PERFECT"}
LW = 2.3
MS = 7.0
LETTER = "abcdefgh"

def style_axis(ax):
    ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.tick_params(axis="both", labelsize=17.0)

TICK_STEPS = (0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0,
              100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 2500.0, 5000.0)

def nice_ticks(hi, lo=0.0, target=5):

    span = max(hi - lo, 1e-9)
    for s in TICK_STEPS:
        n = span / s
        if 3 <= n <= 6:
            return s
    return span / target

def draw_line(ax, x, y, key, zorder=4):
    kw = dict(color=COL[key], ls=LS[key], lw=LW, zorder=zorder)
    if MK[key]:
        kw.update(marker=MK[key], ms=MS, mew=1.1,
                  mfc=(COL[key] if MFC[key] is None else MFC[key]))
    ln, = ax.plot(x, y, **kw)
    return ln

def legend_handles(keys):
    hs = []
    for k in keys:
        kw = dict(color=COL[k], ls=LS[k], lw=LW)
        if MK[k]:
            kw.update(marker=MK[k], ms=MS, mew=1.1,
                      mfc=(COL[k] if MFC[k] is None else MFC[k]))
        hs.append(plt.Line2D([], [], label=LABEL[k], **kw))
    return hs

df = pd.read_csv(CRPS_CSV)
df = df[df.city.isin(CITIES)]
agg = df.groupby("city")[["raw", "mean", "ens"]].mean().loc[order]
A = agg.mean()
redA = 100 * (A.raw - A.ens) / A.raw
redM = 100 * (A.raw - A["mean"]) / A.raw

fig, axes = plt.subplots(2, 4, figsize=(17.0, 7.6), sharex=True)
fig.subplots_adjust(left=0.062, right=0.975, top=0.930, bottom=0.240,
                    wspace=0.38, hspace=0.34)

for k, city in enumerate(order):
    ax = axes[k // 4][k % 4]
    s = df[df.city == city].sort_values("lead")
    x = s.lead.values
    draw_line(ax, x, s.raw.values, "RAW")
    draw_line(ax, x, s["mean"].values, "MEAN")
    draw_line(ax, x, s.ens.values, "DIS")

    top = float(s.raw.max()) * 1.14
    ax.set_ylim(0, top)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks([2, 4, 6, 8, 10])
    st = nice_ticks(top)
    ax.set_yticks(np.arange(0, top + st * 0.5, st))
    ax.set_title(f"({LETTER[k]}) {city}", fontsize=20.0, pad=8, color="#1A1A1A")
    style_axis(ax)
    if k % 4 == 0:
        ax.set_ylabel("CRPS  (mm)", fontsize=20.0)
    if k >= 4:
        ax.set_xlabel("Forecast lead time  (days)", fontsize=20.0)

fig.legend(handles=legend_handles(["RAW", "MEAN", "DIS"]),
           loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 0.004), fontsize=21.0,
           handlelength=3.0, columnspacing=4.0)

png = OUT / "fig06_crps.png"
fit_legend(fig)
fig.savefig(png, dpi=300)
plt.close(fig)
print("[saved]", png)

outA = agg.reset_index()
outA.columns = ["City", "CRPS_RAW", "CRPS_SCC_MEAN", "CRPS_SCC_DIS"]
outA.round(3).to_csv(OUT / "fig06_crps.csv",
                     index=False, encoding="utf-8-sig")
