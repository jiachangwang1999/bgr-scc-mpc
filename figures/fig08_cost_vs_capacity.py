# -*- coding: utf-8 -*-

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import fit_legend
from summary_io import load_summary
import numpy as np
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

rows = []
for ss in SS_LIST:
    for c in CITIES:
        _d = ("mpc_results_paper" if ss == 200 else f"mpc_results_ss{ss:g}")
        s = load_summary(DATA / _d / "summary.csv", city=c)
        r = dict(city=c, ss=ss)
        for a, nm in (("S1", "RAW"), ("S2", "MEAN"), ("S3", "DIS"), ("S4", "PF")):
            O = float(s.loc[a, "sum_O"])
            I = float(s.loc[a, "sum_I_r"])
            B = float(s.loc[a, "sum_B"])
            assert abs(O + I + B) < 0.05, f"{c} ss{ss} {nm}: sumC != -sumB"
            r[nm] = O + I
        rows.append(r)
dc = pd.DataFrame(rows)

ARMS_C = ["RAW", "MEAN", "DIS", "PF"]

fig, axes = plt.subplots(2, 4, figsize=(17.0, 7.6), sharex=True)
fig.subplots_adjust(left=0.068, right=0.978, top=0.930, bottom=0.250,
                    wspace=0.38, hspace=0.34)

for k, city in enumerate(order):
    ax = axes[k // 4][k % 4]
    sub = dc[dc.city == city].sort_values("ss")
    for a in ARMS_C:
        draw_line(ax, sub.ss.values, sub[a].values, a)

    vals = sub[ARMS_C].values.ravel()
    vmax = float(vals.max())
    hi = vmax * 1.12
    ax.set_ylim(0.0, hi)
    st = nice_ticks(hi)
    ax.set_yticks(np.arange(0, hi + st * 0.5, st))
    ax.set_xlim(94, 206)
    ax.set_xticks(SS_LIST)
    ax.set_title(f"({LETTER[k]}) {city}", fontsize=20.0, pad=8, color="#1A1A1A")
    style_axis(ax)
    if k % 4 == 0:
        ax.set_ylabel(r"Total cost  $\Sigma C$  (mm)", fontsize=20.0)
    if k >= 4:
        ax.set_xlabel("Storage capacity\n" r"$S_{s,\max}$  (mm)", fontsize=20.0)

fig.legend(handles=legend_handles(ARMS_C),
           loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.004), fontsize=21.0,
           handlelength=3.0, columnspacing=4.0)

png = OUT / "fig08_cost_vs_capacity.png"
fit_legend(fig)
fig.savefig(png, dpi=300)
plt.close(fig)
print("[saved]", png)

outC = dc[["city", "ss"] + ARMS_C].copy().rename(columns=LABEL)
outC.round(2).to_csv(OUT / "fig08_cost_vs_capacity.csv",
                     index=False, encoding="utf-8-sig")
