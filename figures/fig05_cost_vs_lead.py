# -*- coding: utf-8 -*-

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import fit_legend
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]

OUT = Path(__file__).resolve().parents[1] / "figures_out"
try:
    OUT.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
SRC = ROOT / "figures_out" / "hscan_cost.csv"

C_BASE = "#3E6E9E"
C_GAP = "#D9A247"
C_GAIN = "#B4443A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 14.0,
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

LAT = {"KualaLumpur": 3.14, "Lagos": 6.57, "Mumbai": 19.14, "Guangzhou": 22.88,
       "Sydney": -33.87, "London": 51.51, "Montreal": 45.53, "Chicago": 41.88}

df = pd.read_csv(SRC)
HS = sorted(df["H"].unique().tolist())
assert HS == list(range(1, 11)), HS

df["seg_pf"] = df.PF
df["seg_gap"] = df.RAW - df.PF
df["seg_gain"] = df.RB - df.RAW
_bad = df[df.seg_gap < -1e-6]
if len(_bad):

    print(_bad[["city", "H", "RB", "PF", "RAW", "seg_gap"]].to_string(index=False))

order = sorted(df.city.unique().tolist(), key=lambda c: LAT[c])

fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.8))
fig.subplots_adjust(left=0.072, right=0.918, top=0.918, bottom=0.255,
                    wspace=0.60, hspace=0.42)
letter = "abcdefgh"
BW = 0.70
RBS = {}

for k, city in enumerate(order):
    ax = axes[k // 4][k % 4]
    s = df[df.city == city].sort_values("H")
    rb = float(s.RB.iloc[0])
    assert s.RB.nunique() == 1, f"{city} RB varies with H"

    ax.bar(s.H, s.seg_pf, BW, color=C_BASE, edgecolor="none", zorder=3)
    ax.bar(s.H, s.seg_gap, BW, bottom=s.seg_pf, color=C_GAP,
           edgecolor="none", zorder=3)
    ax.bar(s.H, s.seg_gain, BW, bottom=s.seg_pf + s.seg_gap, color=C_GAIN,
           edgecolor="none", zorder=3)

    ytop = rb * 1.06
    ax.set_ylim(0, ytop)
    RBS[k] = rb
    ax.set_title(f"({letter[k]}) {city}", fontsize=26.0, pad=8, color="#1A1A1A")
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)

    ax.tick_params(axis="both", labelsize=20.0)
    if k % 4 == 0:
        ax.set_ylabel(r"$\Sigma C$  (mm)", fontsize=22.0)
    if k >= 4:
        ax.set_xlabel("Maximum forecast lead $H$\n(days)", fontsize=22.0)

    ax2 = ax.twinx()
    ax2.set_ylim(0, ytop / rb)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=19.5)

    if k % 4 == 3:
        ax2.set_ylabel("Fraction of NO CONTROL", fontsize=14.5, rotation=270, labelpad=12)
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(axis="y", length=2.5, width=0.8)
    ax2.grid(False)

fig.canvas.draw()
for k, ax in enumerate(axes.flat):
    ax.set_yticks([t for t in ax.get_yticks() if t <= RBS[k] + 1e-9])

handles = [
    Patch(facecolor=C_BASE, edgecolor="none", label="PERFECT"),
    Patch(facecolor=C_GAP, edgecolor="none", label="RAW-PERFECT"),
    Patch(facecolor=C_GAIN, edgecolor="none", label="NO CONTROL-RAW"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 0.006), fontsize=23.5, handlelength=2.4,
           columnspacing=3.4)

png = OUT / "fig05_cost_vs_lead.png"
fit_legend(fig)
fig.savefig(png, dpi=300)
fig.savefig(OUT / "fig05_cost_vs_lead.pdf")
plt.close(fig)
print("OK ->", png)

rows = []
for c in order:
    s = df[df.city == c].sort_values("H")
    rb = float(s.RB.iloc[0])
    for _, r in s.iterrows():
        rows.append(dict(city=c, H=int(r.H), RB=round(rb, 2),
                         PF=round(r.PF, 2), RAW=round(r.RAW, 2),
                         seg_PF=round(r.seg_pf, 2),
                         seg_gap=round(r.seg_gap, 2),
                         seg_gain=round(r.seg_gain, 2),
                         frac_PF=round(r.seg_pf / rb, 4),
                         frac_gap=round(r.seg_gap / rb, 4),
                         frac_gain=round(r.seg_gain / rb, 4)))
t = pd.DataFrame(rows)
t.to_csv(OUT / "fig05_cost_vs_lead.csv", index=False, encoding="utf-8-sig")
res = (t.seg_PF + t.seg_gap + t.seg_gain - t.RB).abs().max()
fr = (t.frac_PF + t.frac_gap + t.frac_gain - 1.0).abs().max()
