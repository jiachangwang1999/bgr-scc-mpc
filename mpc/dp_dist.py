# -*- coding: utf-8 -*-

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import mpc_config as CFG

_SCC_DIR = Path(__file__).resolve().parents[1] / "scc"
if str(_SCC_DIR) not in sys.path:
    sys.path.insert(0, str(_SCC_DIR))
from scc_transform import scc_root, load_transform   # noqa: E402

DATA = CFG.DATA_DIR
SCC_DIR = scc_root()
TRANS_DIR = SCC_DIR / "transforms"
CLIM_DIR = SCC_DIR / "climatology"
PARAM_DIR = SCC_DIR / "scc_params"
QUANT_DIR = SCC_DIR / "clim_quantiles"

_PAIR_ROOT = Path(os.environ.get("PAIR_ROOT", str(DATA)))
PAIRED_FC_DIR = _PAIR_ROOT / "paired_fc"
GSOD_DIR = DATA / "gsod_merged"

_CDF_GRID_N = 801
_OUTER_J = 9

_Z_SPAN = 9.0

P_EXTREME = float(CFG.SCC_P_EXTREME)

LEAD_LIST = [int(x) for x in
             os.environ.get("SCC_LEADS", "1,2,3,4,5,6,7,8,9,10").split(",") if x.strip()]

def strata(bounds):

    b = np.asarray(bounds, dtype=float)
    if b.ndim != 1 or len(b) < 2:
        raise ValueError(f"bounds must be 1-D with at least 2 values: {bounds}")
    if np.any(np.diff(b) <= 0):
        raise ValueError(f"bounds must be strictly increasing: {bounds}")
    if b[0] != 0.0 or b[-1] != 1.0:
        raise ValueError(f"bounds must start at 0 and end at 1: {bounds}")
    lev = 0.5 * (b[:-1] + b[1:])
    w = np.diff(b)
    return lev, w / w.sum()

QUANT_LEVELS, QUANT_WEIGHTS = strata(CFG.DP_QUANT_BOUNDS)
CLIM_LEVELS, CLIM_WEIGHTS = strata(CFG.CLIM_QUANT_BOUNDS)

def _merge_duplicates(values, weights, rtol=0.0):

    v = np.round(np.asarray(values, dtype=float), 6)
    w = np.asarray(weights, dtype=float)
    uniq, inv = np.unique(v, return_inverse=True)
    wsum = np.bincount(inv, weights=w, minlength=len(uniq))
    keep = wsum > 0
    return uniq[keep], (wsum[keep] / wsum[keep].sum())

class CityDist:

    def __init__(self, city, obs_max=None):
        self.city = city

        self.tr_obs = load_transform(TRANS_DIR / f"{city}_obs.json")

        self.tr_fc = load_transform(TRANS_DIR / f"{city}_fc_shared.json")

        clim = pd.read_csv(CLIM_DIR / f"{city}.csv")
        self.mu_o = np.zeros(13)
        self.sigma_o = np.zeros(13)
        for _, row in clim.iterrows():
            k = int(row["month"])
            self.mu_o[k] = float(row["mu"])
            self.sigma_o[k] = float(row["sigma"])

        self.params = {}
        for lead in LEAD_LIST:
            p = PARAM_DIR / f"{city}_lead{lead}.json"
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    self.params[lead] = json.load(f)

        gsod = pd.read_csv(GSOD_DIR / f"{city}.csv", parse_dates=["DATE"])
        s = gsod.set_index("DATE").sort_index()["PRCP_mm"]
        clim_s = s.loc[CFG.CLIM_START:CFG.CLIM_END].dropna()
        self.clim_obs = clim_s
        self.obs_max = float(clim_s.max()) if obs_max is None else float(obs_max)

        self._dry_cdf_cache = {}
        self._clim_nodes_cache = {}
        self._y0 = None

    def _y_at_zero(self):

        if self._y0 is None:
            if getattr(self.tr_obs, "kind", "logsinh") == "power":

                self._y0 = 0.0
            else:
                self._y0 = float(np.log(np.sinh(self.tr_obs.eps)) / self.tr_obs.lam)
        return self._y0

    def _branch(self, lead, month, fc_raw):

        p = self.params.get(lead)
        if p is None:
            raise KeyError(f"{self.city} has no SCC params for lead={lead}")
        mu_f = p["a"] + p["b"] * self.mu_o[month]
        sig_f = p["c"] + p["d"] * self.sigma_o[month]
        r = float(p["r"])
        f_c = float(p["f_c"])
        f_t = float(self.tr_fc.transform(np.array([float(fc_raw)]))[0])
        if float(norm.cdf(f_t, loc=mu_f, scale=sig_f)) > P_EXTREME:
            f_t = float(norm.ppf(P_EXTREME, loc=mu_f, scale=sig_f))
        return {
            "f_t": f_t, "f_c": f_c, "mu_f": mu_f, "sig_f": sig_f,
            "mu_o": float(self.mu_o[month]), "sig_o": float(self.sigma_o[month]),
            "r": r,
            "sigma_t": float(np.sqrt(1.0 - r * r) * self.sigma_o[month]),
            "is_wet": f_t > f_c,
        }

    def _dry_cdf_grid(self, lead, month):

        key = (lead, month)
        cached = self._dry_cdf_cache.get(key)
        if cached is not None:
            return cached

        p = self.params.get(lead)
        if p is None:
            raise KeyError(f"{self.city} has no SCC params for lead={lead}")
        a, b, c, d, r = p["a"], p["b"], p["c"], p["d"], p["r"]
        f_c = float(p["f_c"])

        mu_f = a + b * self.mu_o[month]
        sig_f = c + d * self.sigma_o[month]
        mu_o = self.mu_o[month]
        sig_o = self.sigma_o[month]

        Phi_c = float(np.clip(norm.cdf(f_c, loc=mu_f, scale=sig_f), 1e-12, 1.0))
        u = (np.arange(_OUTER_J) + 0.5) / _OUTER_J
        f_out = norm.ppf(u * Phi_c, loc=mu_f, scale=sig_f)

        mu_t = mu_o + r * (sig_o / sig_f) * (f_out - mu_f)      # (J,)
        sig_t = np.sqrt(1.0 - r * r) * sig_o

        lo = float(mu_t.min()) - _Z_SPAN * sig_t
        hi = float(mu_t.max()) + _Z_SPAN * sig_t
        zg = np.linspace(lo, hi, _CDF_GRID_N)
        zz = (zg[:, None] - mu_t[None, :]) / sig_t
        Fz = norm.cdf(zz).mean(axis=1)

        self._dry_cdf_cache[key] = (zg, Fz)
        return zg, Fz

    def _dry_z_quantiles(self, lead, month, levels):

        zg, Fz = self._dry_cdf_grid(lead, month)
        return np.interp(np.asarray(levels, dtype=float), Fz, zg)

    def conditional_nodes(self, lead, valid_date, fc_raw, levels=None,
                          weights=None):

        levels = QUANT_LEVELS if levels is None else np.asarray(levels)
        w = QUANT_WEIGHTS if weights is None else np.asarray(weights)

        month = pd.Timestamp(valid_date).month
        br = self._branch(lead, month, fc_raw)

        if br["is_wet"]:

            mu_t = br["mu_o"] + br["r"] * (br["sig_o"] / br["sig_f"]) * (
                br["f_t"] - br["mu_f"])
            zq = mu_t + br["sigma_t"] * norm.ppf(levels)
        else:

            zq = self._dry_z_quantiles(lead, month, levels)

        R = self.tr_obs.inverse_clipped(zq)
        R = np.clip(R, 0.0, self.obs_max)
        return _merge_duplicates(R, w)

    def conditional_mean(self, lead, valid_dates, fc_raws,
                         n_inner=1024, n_outer=24):

        vd = pd.to_datetime(pd.Series(np.atleast_1d(valid_dates))).to_numpy()
        fcs = np.atleast_1d(np.asarray(fc_raws, dtype=float)).astype(float)
        if len(vd) != len(fcs):
            raise ValueError(
                f"valid_dates and fc_raws length mismatch: {len(vd)} vs {len(fcs)}")
        months = pd.DatetimeIndex(vd).month.to_numpy()
        out = np.full(len(fcs), np.nan)
        for m in np.unique(months):
            sel = np.where(months == m)[0]
            out[sel] = self._conditional_mean_month(
                lead, int(m), fcs[sel], n_inner, n_outer)
        return np.clip(out, 0.0, self.obs_max)

    def _mean_given_normal(self, mu, sigma, n_inner):

        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        sigma = float(sigma)
        y_c = self._y_at_zero()
        p0 = np.clip(norm.cdf(y_c, loc=mu, scale=sigma), 0.0, 1.0 - 1e-12)
        u = (np.arange(n_inner) + 0.5) / n_inner
        lev = p0[:, None] + (1.0 - p0[:, None]) * u[None, :]      # (n, Q)
        y = mu[:, None] + sigma * norm.ppf(lev)
        o = np.clip(self.tr_obs.inverse(y), 0.0, self.obs_max)
        return (o * ((1.0 - p0) / n_inner)[:, None]).sum(axis=1)

    def _conditional_mean_month(self, lead, month, fc_raws, n_inner, n_outer):

        p = self.params.get(lead)
        if p is None:
            raise KeyError(f"{self.city} has no SCC params for lead={lead}")
        a, b, c, d, r = p["a"], p["b"], p["c"], p["d"], p["r"]
        f_c = float(p["f_c"])
        mu_o, sig_o = self.mu_o[month], self.sigma_o[month]
        mu_f = a + b * mu_o
        sig_f = c + d * sig_o
        sigma_t = float(np.sqrt(1.0 - r * r) * sig_o)

        f_t = self.tr_fc.transform(np.asarray(fc_raws, dtype=float))
        ext = norm.cdf(f_t, loc=mu_f, scale=sig_f) > P_EXTREME
        if ext.any():
            f_t = np.where(ext,
                           norm.ppf(P_EXTREME, loc=mu_f, scale=sig_f), f_t)
        wet = f_t > f_c

        out = np.empty(len(f_t), dtype=float)

        if wet.any():

            mu_t = mu_o + r * (sig_o / sig_f) * (f_t - mu_f)
            out[wet] = self._mean_given_normal(mu_t[wet], sigma_t, n_inner)

        if (~wet).any():

            Phi_c = float(np.clip(norm.cdf(f_c, loc=mu_f, scale=sig_f),
                                  1e-12, 1.0))
            u = (np.arange(n_outer) + 0.5) / n_outer
            f_eff = norm.ppf(u[None, :] * Phi_c, loc=mu_f, scale=sig_f)
            mu_t = mu_o + r * (sig_o / sig_f) * (f_eff - mu_f)
            acc = np.zeros(int((~wet).sum()), dtype=float)
            for j in range(n_outer):
                acc += self._mean_given_normal(mu_t[:, j], sigma_t, n_inner)
            out[~wet] = acc / n_outer

        return out

    def is_wet_branch(self, lead, fc_raw):

        p = self.params[lead]
        f_t = float(self.tr_fc.transform(np.array([float(fc_raw)]))[0])
        return f_t > float(p["f_c"])

    def clim_z_quantiles(self, month, levels=None):

        levels = CLIM_LEVELS if levels is None else np.asarray(levels)
        return self.mu_o[month] + self.sigma_o[month] * norm.ppf(levels)

    def clim_nodes(self, month, levels=None, weights=None):

        levels = CLIM_LEVELS if levels is None else np.asarray(levels)
        wts = CLIM_WEIGHTS if weights is None else np.asarray(weights)

        key = (int(month),
               np.asarray(levels, dtype=float).tobytes(),
               np.asarray(wts, dtype=float).tobytes())
        if key not in self._clim_nodes_cache:
            zq = self.clim_z_quantiles(int(month), levels)
            R = np.clip(self.tr_obs.inverse_clipped(zq), 0.0, self.obs_max)
            self._clim_nodes_cache[key] = _merge_duplicates(R, wts)
        return self._clim_nodes_cache[key]

    def empirical_clim_quantiles(self, month, levels=None):

        levels = CLIM_LEVELS if levels is None else np.asarray(levels)
        s = self.clim_obs
        s = s[s.index.month == int(month)]
        if len(s) == 0:
            return None
        return np.quantile(s.values, levels)

    def empirical_clim_mean(self, month):
        s = self.clim_obs
        s = s[s.index.month == int(month)]
        return float(s.mean()) if len(s) else 0.0

def load_raw_fc(city):

    df = pd.read_csv(PAIRED_FC_DIR / f"{city}.csv",
                     parse_dates=["forecast_date", "valid_date"])
    df = df.dropna(subset=["precip_mm"])
    return {(int(r.lead_day), r.valid_date): float(r.precip_mm)
            for r in df.itertuples()}

def build_clim_quantiles(cities=None, verbose=True):

    cities = CFG.CITIES if cities is None else cities
    QUANT_DIR.mkdir(parents=True, exist_ok=True)
    levels = np.asarray(CLIM_LEVELS, dtype=float)
    tag = [f"q{int(round(q*1000)):03d}" for q in levels]
    made = []
    for city in cities:
        cd = CityDist(city)
        rows = []
        for m in range(1, 13):
            an = cd.clim_nodes(m)[0]

            an_q = np.clip(cd.tr_obs.inverse_clipped(cd.clim_z_quantiles(m)),
                           0.0, cd.obs_max)
            em_q = cd.empirical_clim_quantiles(m)
            row = {"city": city, "month": m,
                   "obs_max": round(cd.obs_max, 2),
                   "emp_mean": round(cd.empirical_clim_mean(m), 4),
                   "n_analytic_nodes": len(an)}
            row.update({f"an_{t}": round(float(v), 4) for t, v in zip(tag, an_q)})
            if em_q is not None:
                row.update({f"em_{t}": round(float(v), 4)
                            for t, v in zip(tag, em_q)})
            rows.append(row)
        out = QUANT_DIR / f"{city}.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        made.append(out)
        if verbose:
            pass

    return made

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 92)

    print("=" * 92)
    cd = CityDist("Guangzhou")
    print(f"\n[Guangzhou] obs_max={cd.obs_max:.1f}  "
          f"tr_obs: eps={cd.tr_obs.eps:.4f} lam={cd.tr_obs.lam:.3f} "
          f"c={cd.tr_obs.c:.2f} z_c={cd.tr_obs.z_c:.3f}")

    y0 = cd._y_at_zero()

    for lead in (1, 2, 3):
        p = cd.params[lead]
        print(f"\n-- lead={lead}  a={p['a']:.3f} b={p['b']:.3f} c={p['c']:.3f} "
              f"d={p['d']:.3f} r={p['r']:.3f} f_c={p['f_c']:.4f}")

    lev18, _ = strata(CFG.DP_QUANT_BOUNDS)
    lev512, _ = strata(np.linspace(0.0, 1.0, 513))
    q_a = cd._dry_z_quantiles(1, 2, lev18)
    q_b = cd._dry_z_quantiles(1, 2, lev512)

    R_a, _ = cd.clim_nodes(2)
    R_b, _ = cd.clim_nodes(2, lev512, np.full(512, 1 / 512))

    for fc_raw in (25.0, 80.0, 200.0, 500.0):
        p1 = cd.params[1]
        mu_f = p1["a"] + p1["b"] * cd.mu_o[2]
        sf = p1["c"] + p1["d"] * cd.sigma_o[2]
        f_raw = float(cd.tr_fc.transform(np.array([fc_raw]))[0])
        pcdf = float(norm.cdf(f_raw, loc=mu_f, scale=sf))
        f_cap = min(f_raw, float(norm.ppf(P_EXTREME, loc=mu_f, scale=sf)))
        R, w = cd.conditional_nodes(1, "2021-02-15", fc_raw)
        E = float((R * w).sum())

    raw = load_raw_fc("Guangzhou")
    vds, fcs = [], []
    for (ld, vd), v in raw.items():
        if ld == 1 and pd.Timestamp("2021-01-01") <= vd <= pd.Timestamp("2021-12-31"):
            vds.append(vd)
            fcs.append(v)
    order = np.argsort(vds)
    vds = [vds[i] for i in order]
    fcs = np.asarray([fcs[i] for i in order])
    prev = None
    for q, j in ((256, 8), (512, 16), (1024, 24), (2048, 48)):
        m = cd.conditional_mean(1, vds, fcs, n_inner=q, n_outer=j)
        d = "" if prev is None else f"   vs prev max|delta|={np.abs(m - prev).max():.3e}"

        prev = m
    old = pd.read_csv(CFG.CAL_DIR / "Guangzhou_lead1_S2.csv",
                      parse_dates=["valid_date"])
    old = old[(old["valid_date"] >= "2021-01-01")
              & (old["valid_date"] <= "2021-12-31")]
    old = old.set_index("valid_date")["precip_mm_S2"].reindex(
        pd.DatetimeIndex(vds)).to_numpy()
    ok = np.isfinite(old)

    for fc_raw in (0.0, 0.5, 25.0):
        R, w = cd.conditional_nodes(1, "2021-02-15", fc_raw)
        wet = cd.is_wet_branch(1, fc_raw)
        Em = float(cd.conditional_mean(1, ["2021-02-15"], [fc_raw])[0])

        print(f"      R={np.round(R,3).tolist()}")

    for m in (2, 7):
        R, w = cd.clim_nodes(m)
        an_q = np.clip(cd.tr_obs.inverse_clipped(cd.clim_z_quantiles(m)),
                       0.0, cd.obs_max)
        em_q = cd.empirical_clim_quantiles(m)
