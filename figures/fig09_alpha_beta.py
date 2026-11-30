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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures_out"
try:
    OUT.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
SRC = OUT / "ab_scan_long.csv"

CITIES = ["Sydney", "KualaLumpur", "Lagos", "Mumbai",
          "Guangzhou", "Chicago", "Montreal", "London"]
LAT = {"Sydney": -33.87, "KualaLumpur": 3.14, "Lagos": 6.52, "Mumbai": 19.09,
       "Guangzhou": 23.13, "Chicago": 41.88, "Montreal": 45.53, "London": 51.51}
order = sorted(CITIES, key=lambda c: LAT[c])

C_MPC = "#2E6FB0"
C_SCC = "#C0392B"
C_REF = "#7A7A7A"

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

df = pd.read_csv(SRC, encoding="utf-8-sig")
piv_mpc = df.pivot(index="city", columns="ratio", values="MPC_pp").loc[order]
piv_scc = df.pivot(index="city", columns="ratio", values="SCC_pp").loc[order]
ratios = list(piv_mpc.columns)
eq = df.groupby("ratio")[["MPC_pp", "SCC_pp"]].mean().loc[ratios]

VMIN, VMAX = -15.0, 68.0
norm = TwoSlopeNorm(vmin=VMIN, vcenter=0.0, vmax=VMAX)
CMAP = "RdBu_r"

SHOW = {1 / 5: "1/5", 1 / 4: "1/4", 1 / 3: "1/3", 1 / 2: "1/2", 1.0: "1",
        2.0: "2", 3.0: "3", 4.0: "4", 5.0: "5"}

def fmt_r(x):
    for k, v in SHOW.items():
        if abs(x - k) < 1e-9:
            return v
    return ""

fig = plt.figure(figsize=(17.0, 10.6))
TOP = 0.944
BOT = 0.062
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0],
                      left=0.098, right=0.945, top=TOP, bottom=BOT,
                      wspace=0.30, hspace=0.34)

for row, (piv, key, col, lab, tag, ymax, ystep, chain) in enumerate([
        (piv_mpc, "MPC_pp", C_MPC, "MPC", "a", 60.0, 20.0, "NO CONTROL -> RAW"),
        (piv_scc, "SCC_pp", C_SCC, "Postprocessing", "c", 19.0, 5.0, "RAW -> CALIBRATED")]):

    ax = fig.add_subplot(gs[row, 0])
    M = piv.values.astype(float)
    im = ax.imshow(M, aspect="auto", cmap=CMAP, norm=norm, origin="upper")
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels([fmt_r(r) for r in ratios], fontsize=17.0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=17.0)
    ax.set_xlabel(r"$\alpha/\beta$", fontsize=19.0)
    ax.set_title(f"({tag})  {lab}: {chain}", fontsize=20.0, pad=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=13.5,
                    color=("white" if (v > 44 or v < -9) else "#222222"))
    ax.set_xticks(np.arange(-0.5, len(ratios), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015,
                      ticks=[-20, 0, 20, 40, 60])
    cb.ax.tick_params(labelsize=15.5)
    cb.set_label("Cost reduction  (%)", fontsize=18.0)

    ax2 = fig.add_subplot(gs[row, 1])
    x = np.array(ratios, dtype=float)
    y = eq[key].values.astype(float)
    ax2.axhline(0, color=C_REF, lw=1.0, zorder=1)
    ax2.axvline(1.0, color=C_REF, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
    ax2.plot(x, y, color=col, lw=2.6, marker="o", ms=6.5, mfc=col,
             mec="white", mew=1.0, zorder=4, clip_on=False)
    ax2.set_xscale("log")
    ax2.set_xlim(0.13, 6.6)
    ax2.set_ylim(0.0, ymax)
    ax2.set_xticks([0.2, 0.5, 1, 2, 5])
    ax2.set_xticklabels(["1/5", "1/2", "1", "2", "5"], fontsize=17.0)
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.tick_params(axis="x", which="minor", length=0)
    ax2.set_yticks(np.arange(0.0, ymax + 1e-9, ystep))
    ax2.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(labelsize=17.0)
    ax2.set_xlabel(r"$\alpha/\beta$", fontsize=19.0)
    ax2.set_ylabel("Cost reduction  (%)", fontsize=19.0)
    ax2.set_title(f"({chr(ord(tag)+1)})  {lab}: eight-city mean",
                  fontsize=20.0, pad=10)
    y1 = float(eq.loc[1.0, key])
    OFF = (-5, 6)
    for xx, yy in [(1.0, y1), (x[0], y[0]), (x[-1], y[-1])]:
        ax2.annotate(f"{yy:.1f}", xy=(xx, yy), xytext=OFF,
                     textcoords="offset points", fontsize=15.0, color=col,
                     ha="right", va="bottom")

png = OUT / "fig09_alpha_beta.png"
fit_legend(fig)
fig.savefig(png, dpi=300)
plt.close(fig)
print("[saved]", png)

print("[r=1/5] MPC %.2f  SCC %.2f" % (eq.iloc[0].MPC_pp, eq.iloc[0].SCC_pp))
print("[r=5]   MPC %.2f  SCC %.2f" % (eq.iloc[-1].MPC_pp, eq.iloc[-1].SCC_pp))
