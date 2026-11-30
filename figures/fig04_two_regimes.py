# -*- coding: utf-8 -*-

import os
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import fit_legend
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DATA = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))
OUT = Path(__file__).resolve().parents[1] / "figures_out"
try:
    OUT.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
SSMAX = 200.0

C_RB = "#9A9A9A"
C_RAW = "#3E8E5A"
C_PF = "#2E6FB0"
C_OBS = C_PF
C_FC = C_RAW

SUF = os.environ.get("G41A_SUFFIX", "")

CASE_B = dict(city="Chicago", start="2022-04-15", end="2022-10-13",
              tag="(b)", head="Chicago, Apr-Oct 2022")
_ov = os.environ.get("G41A_CASE_B", "").strip()   # "city|start|end|head"
if _ov:
    _c, _s, _e, _h = [x.strip() for x in _ov.split("|")]
    CASE_B = dict(city=_c, start=_s, end=_e, tag="(b)", head=_h)

CASES = [

    dict(city="KualaLumpur", start="2021-09-19", end="2022-03-19",
         tag="(a)", head="Kuala Lumpur, Sep 2021-Mar 2022"),
    CASE_B,
]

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

def load(city, arm):
    return (pd.read_csv(Path(os.environ.get("MPC_RESULTS_DIR",
                                            str(DATA / "mpc_results_paper"))) / f"{city}_{arm}.csv",
                        parse_dates=["date"]).set_index("date").sort_index())

def lead1_forecast(city):
    pair = Path(os.environ.get("PAIR_ROOT", str(DATA))) / "tigge_cities"
    t = pd.read_csv(pair / f"{city}.csv", parse_dates=["valid_date"])
    t = t[t.lead_day == 1]
    return t.set_index("valid_date")["precip_mm"].astype(float).groupby(level=0).mean()

LS_RB = "-"
LS_RAW = (0, (6.0, 2.2))
LS_PF = (0, (3.0, 1.5, 0.7, 1.5))
LS_FC = (0, (1.5, 1.7))
ARMS = (("S0", C_RB, "NC", 1.55, 1.00, LS_RB),
        ("S1", C_RAW, "RAW", 1.55, 1.00, LS_RAW),
        ("S4", C_PF, "PF", 1.55, 1.00, LS_PF))

rows = []

CACHE = []
for cs in CASES:
    city = cs["city"]
    s = pd.Timestamp(cs["start"])
    e = pd.Timestamp(cs["end"])
    full = {a: load(city, a) for a, _, _, _, _, _ in ARMS}
    d = {a: full[a].loc[s:e] for a in full}
    idx = d["S0"].index
    obs = d["S0"]["R"].astype(float)
    fc = lead1_forecast(city).reindex(idx)
    CACHE.append(dict(cs=cs, s=s, e=e, d=d, idx=idx, obs=obs, fc=fc,
                      cost={a: np.cumsum(-d[a]["B_t"].values) for a in d}))

SH_RAIN = max(max(np.nanmax(c["obs"].values),
                  np.nanmax(c["fc"].dropna().values) if c["fc"].notna().any() else 0.0)
              for c in CACHE) * 1.14
SH_W = max(max(c["d"][a]["W_act"].max() for a in c["d"]) for c in CACHE)
SH_LO = min(min(c["cost"][a].min() for a in c["cost"]) for c in CACHE)
SH_HI = max(max(c["cost"][a].max() for a in c["cost"]) for c in CACHE)

fig, axes = plt.subplots(4, 2, figsize=(11.6, 9.0), sharex="col",
                         gridspec_kw=dict(height_ratios=[1.15, 1.02, 0.80, 1.08],
                                          hspace=0.26, wspace=0.235))

for j, cc in enumerate(CACHE):
    cs, s, e, d, idx, obs, fc, cost = (cc["cs"], cc["s"], cc["e"], cc["d"],
                                       cc["idx"], cc["obs"], cc["fc"], cc["cost"])
    city = cs["city"]

    ax = axes[0, j]
    ax.bar(idx, obs.values, width=0.85, color=C_OBS, alpha=0.85, linewidth=0, zorder=2)
    ax.plot(idx, fc.values, color=C_FC, lw=1.35, ls=LS_FC, zorder=3)
    if j == 0:
        ax.set_ylabel("Rainfall\n(mm d$^{-1}$)", fontsize=15.0)
    ax.set_title(f"{cs['tag']}  {cs['head']}", fontsize=18.5, loc="center", pad=10,
                 fontweight="normal")
    ax.set_ylim(0, SH_RAIN)

    ax = axes[1, j]
    for a, col, _, lww, al, ls in ARMS:
        ax.plot(idx, d[a]["S_s"].values, color=col, lw=lww, alpha=al, ls=ls, zorder=3)
    ax.axhline(SSMAX, color="#9A9A9A", ls="--", lw=0.9, zorder=1)
    if j == 0:
        ax.set_ylabel("Storage\n$S_s$ (mm)", fontsize=15.0)
        ax.text(s + pd.Timedelta(days=6), SSMAX - 4, "$S_{s,\\max}$", va="top", ha="left",
                fontsize=13.0, color="#6E6E6E", clip_on=False, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.9))
    ax.set_ylim(0, SSMAX * 1.10)

    ax = axes[2, j]
    for a, col, _, lww, al, ls in ARMS:
        ax.plot(idx, d[a]["W_act"].values, color=col, lw=lww, alpha=al, ls=ls, zorder=3)
    if j == 0:
        ax.set_ylabel("Release\n$W$ (mm d$^{-1}$)", fontsize=15.0)
    ax.set_ylim(-0.06 * SH_W, SH_W * 1.18)

    ax = axes[3, j]
    for a, col, _, lww, al, ls in ARMS:
        ax.plot(idx, cost[a], color=col, lw=lww, alpha=al, ls=ls, zorder=3)
    ax.axhline(0, color="#B0B0B0", lw=0.8)
    if j == 0:
        ax.set_ylabel("Cumulative cost\n$\\sum C_t$ (mm)", fontsize=15.0)

    c_lo = min(0.0, min(float(cost[a].min()) for a in cost))
    c_hi = max(float(cost[a].max()) for a in cost)
    pad = max((c_hi - c_lo) * 0.16, 5)
    ax.set_ylim(c_lo - pad, c_hi + pad * 1.3)

    items = []
    for a, col, _, _, _, _ in ARMS:
        raw = float(cost[a][-1])
        if any(abs(raw - pv) < 1.0 for pv, _ in items):
            continue
        items.append((raw, col))
    items.sort(key=lambda t: t[0])
    y0, y1 = ax.get_ylim()
    gap = 0.11 * max(y1 - y0, 1e-9)
    placed = []
    for raw, col in items:
        y = raw
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(f"{round(raw):.0f}", xy=(1.0, y),
                    xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", color=col, fontsize=13.0,
                    va="center", ha="left", fontweight="bold", annotation_clip=False)

    for k in range(4):
        axes[k, j].grid(axis="y", color="#DCDCDC", lw=0.6)
        axes[k, j].set_axisbelow(True)
        for sp in ("top", "right"):
            axes[k, j].spines[sp].set_visible(False)
        axes[k, j].tick_params(labelsize=13.8)
        if k < 3:
            axes[k, j].tick_params(axis="x", labelbottom=False)

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(s - pd.Timedelta(days=2), e + pd.Timedelta(days=2))

    rows.append(dict(
        case=cs["head"], city=city, start=str(s.date()), end=str(e.date()),
        days=len(idx),
        days_calendar=int((e - s).days) + 1,
        days_missing=int((e - s).days) + 1 - len(idx),
        sumR=round(float(obs.sum()), 1),
        cost_RB=round(float(cost["S0"][-1]), 1) + 0.0,
        cost_RAW=round(float(cost["S1"][-1]), 1) + 0.0,
        cost_PF=round(float(cost["S4"][-1]), 1) + 0.0,
        sumO_RB=round(float(d["S0"].O.sum()), 1),
        sumO_RAW=round(float(d["S1"].O.sum()), 1),
        sumO_PF=round(float(d["S4"].O.sum()), 1),
        sumIr_RB=round(float(d["S0"].I_r.sum()), 1),
        sumIr_RAW=round(float(d["S1"].I_r.sum()), 1),
        sumIr_PF=round(float(d["S4"].I_r.sum()), 1),
        sumW_RB=round(float(d["S0"].W_act.sum()), 1),
        sumW_RAW=round(float(d["S1"].W_act.sum()), 1),
        sumW_PF=round(float(d["S4"].W_act.sum()), 1),
        S_start=round(float(d["S0"].S_s.iloc[0]), 1),
        S_end_RB=round(float(d["S0"].S_s.iloc[-1]), 1),
        S_end_RAW=round(float(d["S1"].S_s.iloc[-1]), 1),
        S_end_PF=round(float(d["S4"].S_s.iloc[-1]), 1),
    ))

handles = [
    Patch(facecolor=C_OBS, alpha=0.85, label="Observed rainfall"),
    Line2D([], [], color=C_FC, lw=1.35, ls=LS_FC, label="RAW forecast (lead 1)"),
    Line2D([], [], color=C_RB, lw=1.55, ls=LS_RB, label="NO CONTROL"),
    Line2D([], [], color=C_RAW, lw=1.55, ls=LS_RAW, label="RAW"),
    Line2D([], [], color=C_PF, lw=1.55, ls=LS_PF, label="PERFECT"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=16.0, bbox_to_anchor=(0.5, 0.006), handlelength=2.2,
           columnspacing=2.3)
fig.subplots_adjust(left=0.115, right=0.955, top=0.950, bottom=0.108)

png = OUT / f"fig04_two_regimes{SUF}.png"
fit_legend(fig)
fig.savefig(png, dpi=300)
plt.close(fig)
print("saved", png)

df = pd.DataFrame(rows)
df.to_csv(OUT / f"fig04_two_regimes{SUF}.csv", index=False, encoding="utf-8-sig")
print(df.T.to_string())
