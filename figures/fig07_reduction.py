# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import fit_legend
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
LABEL = {"RB": "RB", "RAW": "RAW", "MEAN": "CALIBRATED MEAN",
         "DIS": "CALIBRATED", "PF": "PERFECT"}

_SUMMARY = (Path(os.environ.get("MPC_RESULTS_DIR", str(DATA / "mpc_results_paper")))
            / "summary.csv")

rows = {}
for c in CITIES:
    s = load_summary(_SUMMARY, city=c)
    b = s["sum_B"]
    rows[c] = dict(RB=-b["S0"], RAW=-b["S1"], MEAN=-b["S2"],
                   DIS=-b["S3"], PF=-b["S4"])
h = pd.DataFrame(rows).T.loc[order]

ARMS_B = ["RAW", "MEAN", "DIS", "PF"]
red = pd.DataFrame({a: (h.RB - h[a]) / h.RB * 100.0 for a in ARMS_B})
mean_row = red.mean()

fig, ax = plt.subplots(figsize=(17.0, 6.8))
fig.subplots_adjust(left=0.088, right=0.985, top=0.860, bottom=0.230)

STEP = 1.12
BW, OFF = 0.152, 0.210
XB = {c: i * STEP for i, c in enumerate(order)}
XB["Mean"] = (len(order) - 1) * STEP + 1.22
for c in order + ["Mean"]:
    vals = mean_row if c == "Mean" else red.loc[c]
    for j, a in enumerate(ARMS_B):
        v = float(vals[a])
        x = XB[c] + (j - 1.5) * OFF
        ax.bar(x, v, width=BW, color=COL[a], edgecolor="none", zorder=3)
        ax.text(x, v + 2.5, f"{v:.1f}", rotation=90, va="bottom", ha="center",
                fontsize=15.0, color="#3A3A3A", zorder=4)

ax.axvline(XB["Mean"] - 0.62, color="#C8CFD6", lw=1.0, ls=(0, (3, 2.4)), zorder=1)
ax.set_xlim(-0.62, XB["Mean"] + 0.64)
CLEAN = "--clean" in sys.argv
ax.set_ylim(0, 112 if CLEAN else 120)
ax.set_yticks(range(0, 101, 20))
ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", labelsize=18.0)
ax.tick_params(axis="x", pad=14.0)
ax.set_xticks([XB[c] for c in order + ["Mean"]])
ax.set_xticklabels(order + ["Mean\n(8 cities)"], fontsize=19.0, rotation=18,
                   ha="center", va="top", rotation_mode="anchor")
ax.get_xticklabels()[-1].set_fontweight("bold")
ax.get_xticklabels()[-1].set_rotation(0)
ax.get_xticklabels()[-1].set_ha("center")

ax.set_ylabel("Cost reduction\nrelative to NO CONTROL  (%)", fontsize=20.0, labelpad=10)
ax.axhline(0, color="#3A3A3A", lw=1.2, zorder=5)

FORM = r"Cost reduction of experiment $i$:   $100\times\dfrac{C_{\mathrm{NC}}-C_i}{C_{\mathrm{NC}}}$"
if not CLEAN:
    ax.text(0.976, 0.972, FORM, transform=ax.transAxes,
            ha="right", va="top", fontsize=19.5, color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.40", facecolor="white",
                      edgecolor="#D5D5D5", lw=0.8), zorder=8)

handles = [plt.Rectangle((0, 0), 1, 1, fc=COL[a], ec="none") for a in ARMS_B]
ax.legend(handles, [LABEL[a] for a in ARMS_B], frameon=False, fontsize=23.0, ncol=4,
          loc="lower center", bbox_to_anchor=(0.5, 1.008),
          handlelength=2.4, handleheight=1.0, columnspacing=3.0)

png = OUT / ("fig07_reduction_caption.png" if CLEAN
             else "fig07_reduction.png")
fit_legend(fig)
fig.savefig(png, dpi=300)
plt.close(fig)
print("[saved]", png)
