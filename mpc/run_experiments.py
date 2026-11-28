# -*- coding: utf-8 -*-

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import mpc_config as CFG
from bgr_step import bgr_step
from mpc_optimizer import mpc_optimize_one_step, backward_dp
from et_data import ETLookup

DATA = CFG.DATA_DIR
GSOD_DIR = CFG.GSOD_DIR
CAL_DIR = CFG.CAL_DIR
S2_DIR = CFG.S2_DIR
CAL_SHUF_DIR = CFG.CAL_SHUF_DIR
TIGGE_DIR = CFG.TIGGE_DIR
OUT_DIR = CFG.OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

CITIES = CFG.CITIES
EXPERIMENTS = CFG.EXPERIMENTS

EVAL_START = pd.Timestamp(CFG.EVAL_START)
EVAL_END = pd.Timestamp(CFG.EVAL_END)
SUMMARY_MONTHS = CFG.SUMMARY_MONTHS

LEAD_DAYS = CFG.LEAD_DAYS
DELTA_G = CFG.DELTA_G
DELTA_W = CFG.DELTA_W
S_G0 = CFG.S_G0
S_S0 = CFG.S_S0
PARAMS = CFG.BGR_PARAMS

S0_G_RATE = CFG.S0_G_RATE
S0_W = CFG.S0_W

MISSING_OBS_POLICY = CFG.MISSING_OBS_POLICY
FILL_FC_LEAD = CFG.FILL_FC_LEAD
FILL_FC_SOURCE = CFG.FILL_FC_SOURCE
FC_MISSING_FALLBACK = CFG.FC_MISSING_FALLBACK
USABLE_DAY_RULE = CFG.USABLE_DAY_RULE
WRITE_FILLED_DAYS = CFG.WRITE_FILLED_DAYS

FORECAST_LEADS = list(range(1, LEAD_DAYS))

LEAD_DROP_ON_MISSING_OBS = False

def load_gsod(city):

    df = pd.read_csv(GSOD_DIR / f"{city}.csv", parse_dates=["DATE"])
    return df.set_index("DATE").sort_index()["PRCP_mm"]

def load_s2(city, lead):

    df = pd.read_csv(S2_DIR / f"{city}_lead{lead}_S2.csv",
                     parse_dates=["valid_date"])
    return dict(zip(df["valid_date"], df["precip_mm_S2"].astype(float)))

def load_s3_shuffled(city, lead):
    df = pd.read_csv(CAL_SHUF_DIR / f"{city}_lead{lead}_S3.csv",
                     parse_dates=["valid_date"])
    return {vd: sub.sort_values("member")["precip_mm_S3"].values.astype(np.float32)
            for vd, sub in df.groupby("valid_date")}

def load_tigge(city, lead):
    df = pd.read_csv(TIGGE_DIR / f"{city}.csv", parse_dates=["valid_date"])
    df = df[df["lead_day"] == lead]
    return dict(zip(df["valid_date"], df["precip_mm"].astype(float)))

def load_pseudo(city, lead, source):

    tg = load_tigge(city, lead)
    if source == "tigge":
        return tg, 0
    if source != "S2":
        raise ValueError(f"unknown FILL_FC_SOURCE: {source!r}")
    s2 = load_s2(city, lead)
    n_fallback = len(set(tg) - set(s2))
    merged = dict(tg)
    merged.update(s2)
    return merged, n_fallback

def load_climatology(gsod, clim_start=None, clim_end=None):

    clim_start = clim_start or CFG.CLIM_START
    clim_end = clim_end or CFG.CLIM_END
    s = gsod.loc[clim_start:clim_end].dropna()
    return s.groupby(s.index.month).mean().to_dict()

def detect_M(raw_fc, default):

    for d in raw_fc.values():
        for v in d.values():
            a = np.atleast_1d(np.asarray(v))
            if a.size > 1:
                return int(a.size)
    return int(default)

def build_dp_ctx(city, et_monthly):

    from dp_dist import CityDist, load_raw_fc
    return {
        "dist": CityDist(city),
        "raw_fc": load_raw_fc(city),
        "terminal": CFG.DP_TERMINAL,
        "price": CFG.DP_TERMINAL_PRICE,
    }

def s3_fc_from_ctx(dp_ctx):

    out = {k: {} for k in FORECAST_LEADS}
    for (lead, vd), v in dp_ctx["raw_fc"].items():
        if lead in out:
            out[lead][vd] = v
    return out

def _make_dp_nodes(dp_ctx, lead, vd, fc_point, fc_members, fc_raw, counters):

    from dp_dist import QUANT_LEVELS, QUANT_WEIGHTS, _merge_duplicates
    dist = dp_ctx["dist"]

    if fc_raw is not None:
        try:
            R, w = dist.conditional_nodes(lead, vd, fc_raw)
            counters["analytic"] = counters.get("analytic", 0) + 1
            return R, w
        except Exception:
            counters["analytic_fail"] = counters.get("analytic_fail", 0) + 1

    if fc_members is not None:
        a = np.asarray(fc_members, dtype=float)
        if a.size == 0:
            pass
        elif np.all(a == a[0]):

            counters["point"] = counters.get("point", 0) + 1
            return np.array([float(a[0])]), np.array([1.0])
        else:

            R = np.quantile(a, QUANT_LEVELS)
            counters["empirical"] = counters.get("empirical", 0) + 1
            return _merge_duplicates(R, QUANT_WEIGHTS)

    counters["point"] = counters.get("point", 0) + 1
    return np.array([float(fc_point)]), np.array([1.0])

def dp_overflow_check(df, truth, et_monthly, city,
                      lead_days=None, min_W=1e-9):

    lead_days = CFG.LEAD_DAYS if lead_days is None else lead_days
    d = df.reset_index(drop=True)
    if len(d) == 0:
        return [], {}
    pre_g = [CFG.S_G0] + list(d["S_g"].values[:-1])
    pre_s = [CFG.S_S0] + list(d["S_s"].values[:-1])

    rows = []
    for j in range(len(d)):
        w_act = float(d.loc[j, "W_act"])
        if w_act <= min_W:
            continue
        Sg, Ss = float(pre_g[j]), float(pre_s[j])
        ovf = 0.0
        for k in range(lead_days):
            jj = j + k
            if jj >= len(d):
                break
            tt = d.loc[jj, "date"]
            R = float(truth.get(tt, np.nan))
            if not np.isfinite(R):
                R = float(d.loc[jj, "R"])
            G = float(d.loc[jj, "G_dec"])
            W = 0.0 if k == 0 else float(d.loc[jj, "W_dec"])
            Sg, Ss, dg = bgr_step(Sg, Ss, R, G, W, PARAMS,
                                  int(d.loc[jj, "t_day"]),
                                  ET_value=float(et_monthly.get(tt.month, 3.0)))
            ovf += float(dg["O"])
        rows.append({
            "city": city, "exp": str(d.loc[j, "exp"]), "date": d.loc[j, "date"],
            "S_s_pre": round(float(pre_s[j]), 3),
            "S_g_pre": round(float(pre_g[j]), 3),
            "R": round(float(d.loc[j, "R"]), 3),
            "G_dec": float(d.loc[j, "G_dec"]),
            "W_act": round(w_act, 3),
            "counterfactual_overflow": round(ovf, 4),
            "necessary": bool(ovf > 1e-9),
        })
    n = len(rows)
    n_nec = sum(1 for r in rows if r["necessary"])
    stats = {"n_dump_days": n, "n_dump_necessary": n_nec,
             "n_dump_unnecessary": n - n_nec,
             "sum_W_act": round(float(d["W_act"].sum()), 2)}
    return rows, stats

def build_truth(obs, pseudo):

    dates = pd.date_range(EVAL_START,
                          EVAL_END + pd.Timedelta(days=LEAD_DAYS - 1), freq="D")
    truth, filled, unfillable = {}, set(), []
    for d in dates:
        v = obs.get(d, np.nan)
        if not pd.isna(v):
            truth[d] = float(v)
            continue
        p = pseudo.get(d, np.nan)
        if pd.isna(p):
            unfillable.append(d)
            continue
        truth[d] = float(p)
        filled.add(d)
    return truth, filled, unfillable

def build_usable_days(city, obs, truth, fc_by_arm):

    if MISSING_OBS_POLICY == "fill_fc":
        usable = [d for d in pd.date_range(EVAL_START, EVAL_END, freq="D")
                  if d in truth]
        dropped = [{"city": city, "date": d, "reason": "no_obs_no_forecast"}
                   for d in pd.date_range(EVAL_START, EVAL_END, freq="D")
                   if d not in truth]
        return usable, dropped

    usable, dropped = [], []
    for t in pd.date_range(EVAL_START, EVAL_END, freq="D"):
        reason = None
        if pd.isna(obs.get(t, np.nan)):
            reason = "obs_missing_today"
        elif USABLE_DAY_RULE in ("B", "C"):
            for k in FORECAST_LEADS:
                if pd.isna(obs.get(t + pd.Timedelta(days=k), np.nan)):
                    reason = f"obs_missing_ahead(+{k}d)"
                    break
        if reason is None and USABLE_DAY_RULE == "C":
            for arm, sets in fc_by_arm.items():
                if sets is None:
                    continue
                for k in FORECAST_LEADS:
                    if (t + pd.Timedelta(days=k)) not in sets[k]:
                        reason = f"fc_missing:{arm}(+{k}d)"
                        break
                if reason:
                    break
        (dropped if reason else usable).append(
            {"city": city, "date": t, "reason": reason} if reason else t)
    return usable, dropped

def run_one_experiment(city, exp_name, truth, filled, raw_fc, ensemble, M,
                       clim, et_monthly, usable, fixed_G=None, perfect=False,
                       dp_ctx=None, dp_diag=None, dp_analytic=False):

    S_g, S_s = S_G0, S_S0
    records = []

    n_fill_obs_missing = 0
    n_fill_arm_missing = 0
    n_days_with_fill = 0
    n_lead_dropped = 0
    n_days_lead_short = 0
    n_opt_fail = 0
    M_used = None
    dp_counters = {}

    for t in usable:

        i = (t - EVAL_START).days

        R_t = float(truth[t])
        r_src = "pseudo" if t in filled else "obs"

        fill_obs = fill_arm = 0
        n_drop_today = 0
        lead_eff = np.nan
        lead_offsets = None
        opt = None

        if fixed_G is not None:

            G_t, W_t = float(fixed_G), float(S0_W)
        else:

            forecasts = []
            kept_leads = []
            if dp_ctx is not None:
                nodes = [None] * LEAD_DAYS
                nodes[0] = (np.array([R_t], dtype=float), np.array([1.0]))

            for k in FORECAST_LEADS:
                vd = t + pd.Timedelta(days=k)
                fc_point, fc_members, fc_raw = None, None, None

                if (LEAD_DROP_ON_MISSING_OBS and dp_ctx is not None
                        and (vd in filled or vd not in truth)):
                    n_drop_today += 1
                    continue

                if perfect:
                    fc_point = float(truth[vd])

                elif vd in filled:
                    fc_point = float(truth[vd])
                    if ensemble:

                        fc_members = np.full(M, fc_point, dtype=np.float32)
                    fill_obs += 1

                else:
                    v = raw_fc.get(k, {}).get(vd, None)
                    if v is not None and not np.any(
                            np.isnan(np.asarray(v, dtype=float))):
                        if ensemble:
                            a = np.atleast_1d(np.asarray(v, dtype=float))
                            fc_members = a.astype(np.float32)
                            fc_point = float(a.mean())
                        else:
                            fc_point = float(v)
                        if dp_analytic:

                            fc_raw = dp_ctx["raw_fc"].get((k, vd))
                    else:
                        if FC_MISSING_FALLBACK == "truth":
                            fc_point = float(truth[vd])
                        else:
                            fc_point = float(clim.get(vd.month, 0.0))
                        if ensemble:
                            fc_members = np.full(M, fc_point, dtype=np.float32)
                        fill_arm += 1

                forecasts.append(fc_members if fc_members is not None else fc_point)

                if dp_ctx is not None:
                    nodes[k] = _make_dp_nodes(
                        dp_ctx, k, vd, fc_point, fc_members, fc_raw,
                        dp_counters)
                    kept_leads.append(k)

            if fill_obs or fill_arm:
                n_days_with_fill += 1
                n_fill_obs_missing += fill_obs
                n_fill_arm_missing += fill_arm

            if dp_ctx is not None:
                if LEAD_DROP_ON_MISSING_OBS:
                    lead_offsets = [0] + kept_leads
                    nodes = [nodes[0]] + [nodes[k] for k in kept_leads]
                lead_eff = len(nodes)
                if lead_eff < LEAD_DAYS:
                    n_days_lead_short += 1
            n_lead_dropped += n_drop_today

            ET_t_fc = float(et_monthly.get(t.month, 3.0))
            if lead_eff == lead_eff:
                ET_seq = np.full(int(lead_eff), ET_t_fc, dtype=np.float32)
            else:
                ET_seq = np.full(LEAD_DAYS, ET_t_fc, dtype=np.float32)

            if dp_ctx is not None:

                try:
                    opt = backward_dp(
                        S_g0=S_g, S_s0=S_s,
                        nodes=nodes,
                        params=PARAMS,
                        t_day_start=i,
                        lead_days=int(lead_eff),
                        day_offsets=lead_offsets,
                        ET_seq=ET_seq,
                        terminal=dp_ctx.get("terminal"),
                        terminal_price=dp_ctx.get("price"),
                    )
                    G_t, W_t = opt["G_0"], opt["W_0"]
                except Exception as e:
                    n_opt_fail += 1
                    opt = None
                    if n_opt_fail <= 3:
                        print(f"  [warn] {city} {vd}: "
                              f"DP failed, {type(e).__name__}: {e}")

                    G_t, W_t = 0.0, 0.0
            else:

                if ensemble:

                    M_used = int(M)
                    rain_fc = np.zeros((LEAD_DAYS, M_used), dtype=np.float32)
                    rain_fc[0, :] = R_t
                    for k in range(len(FORECAST_LEADS)):
                        a = np.atleast_1d(np.asarray(forecasts[k], dtype=float))
                        if a.size == 1:
                            a = np.full(M_used, a[0], dtype=np.float32)
                        elif a.size != M_used:
                            raise ValueError(
                                f"ensemble arm {exp_name} day {k} member count {a.size} != M={M_used}")
                        rain_fc[k + 1, :] = a
                else:
                    M_used = 1
                    rain_fc = np.zeros((LEAD_DAYS, 1), dtype=np.float32)
                    rain_fc[0, 0] = R_t
                    for k in range(len(FORECAST_LEADS)):
                        rain_fc[k + 1, 0] = float(forecasts[k])

                try:
                    opt = mpc_optimize_one_step(
                        S_g0=S_g, S_s0=S_s,
                        rain_forecast=rain_fc,
                        params=PARAMS,
                        t_day_start=i,
                        lead_days=LEAD_DAYS,
                        delta_G=DELTA_G, delta_W=DELTA_W,
                        ET_forecast=ET_seq,
                    )
                    G_t, W_t = opt["G_0"], opt["W_0"]
                except Exception as e:
                    n_opt_fail += 1
                    opt = None
                    if n_opt_fail <= 3:
                        print(f"  [warn] {city} {vd}: "
                              f"DP failed, {type(e).__name__}: {e}")

                    G_t, W_t = 0.0, 0.0

        ET_t = float(et_monthly.get(t.month, 3.0))
        S_g_new, S_s_new, diag = bgr_step(
            S_g=S_g, S_s=S_s, R=R_t, G=G_t, W=W_t,
            params=PARAMS, t_day=i, ET_value=ET_t,
        )

        records.append({
            "date": t,
            "city": city,
            "exp": exp_name,
            "t_day": i,
            "R": R_t,
            "R_src": r_src,
            "fc_fill_leads": fill_obs + fill_arm,
            "fc_fill_obs_missing": fill_obs,
            "fc_fill_arm_missing": fill_arm,
            "lead_eff": lead_eff,
            "n_lead_dropped": n_drop_today,
            "P_eff": float(diag["P_eff"]),
            "is_wet": bool(diag["is_wet"]),
            "G_dec": G_t,
            "W_dec": W_t,
            "V": float(diag["V"]),
            "G_act": float(diag["G_act"]),
            "W_act": float(diag["W_act"]),
            "O": float(diag["O"]),
            "I_s": float(diag["I_s"]),
            "ET_g": float(diag["ET_g"]),
            "ET_s": float(diag["ET_s"]),
            "I_r": float(diag["I_r"]),
            "P_t": float(diag["P_t"]),
            "S_g": float(S_g_new),
            "S_s": float(S_s_new),
            "B_t": float(diag["B_t"]),
        })
        if dp_diag is not None and opt is not None:
            dp_diag.append({
                "city": city, "exp": exp_name, "date": t, "t_day": i,
                "S_g_pre": round(S_g, 4), "S_s_pre": round(S_s, 4),
                "R": round(R_t, 4), "is_wet": bool(diag["is_wet"]),
                "G_dec": G_t, "W_dec": W_t,
                "W_act": round(float(diag["W_act"]), 4),
                "O": round(float(diag["O"]), 4),
                "S_s_post": round(float(S_s_new), 4),

                "dV1_dSs": round(float(opt.get("dV1_dSs", np.nan)), 5),
                "V_1_at_s0": round(float(opt.get("V_1_at_s0", np.nan)), 5),
                "terminal": dp_ctx.get("terminal") if dp_ctx else "",
                "terminal_price": round(float(opt.get("terminal_price",
                                                      np.nan)), 4),
                "n_nodes": "-".join(str(n) for n in opt.get("n_nodes", [])),
            })
        S_g = float(S_g_new)
        S_s = float(S_s_new)

    stats = {
        "n_fill_leads": n_fill_obs_missing + n_fill_arm_missing,
        "n_fill_obs_missing": n_fill_obs_missing,
        "n_fill_arm_missing": n_fill_arm_missing,
        "n_days_with_fill": n_days_with_fill,
        "n_opt_fail": n_opt_fail,
        "M": M_used,

        "n_dp_analytic": dp_counters.get("analytic", 0),
        "n_dp_empirical": dp_counters.get("empirical", 0),
        "n_dp_point": dp_counters.get("point", 0),
        "n_dp_analytic_fail": dp_counters.get("analytic_fail", 0),
    }
    return pd.DataFrame(records), stats

def summarize(df, stats, city, exp, elapsed, n_usable, n_dropped, n_truth_pseudo):

    w = df[df["date"].dt.month.isin(SUMMARY_MONTHS)]
    n_d = max(len(w), 1)
    return {
        "city": city, "exp": exp,

        "n_days": len(w),
        "n_usable_all_year": n_usable,
        "n_dropped": n_dropped,
        "n_truth_pseudo": n_truth_pseudo,

        "sum_B": round(w["B_t"].sum(), 2),
        "sum_G": round(w["G_act"].sum(), 2),
        "sum_O": round(w["O"].sum(), 2),
        "sum_I_r": round(w["I_r"].sum(), 2),
        "sum_R": round(w["R"].sum(), 2),

        "B_per_day": round(w["B_t"].sum() / n_d, 3),
        "G_per_day": round(w["G_act"].sum() / n_d, 3),
        "O_per_day": round(w["O"].sum() / n_d, 3),
        "I_r_per_day": round(w["I_r"].sum() / n_d, 3),
        "R_per_day": round(w["R"].sum() / n_d, 3),
        "mean_S_s": round(w["S_s"].mean(), 2),
        "max_S_s": round(w["S_s"].max(), 2),
        "n_wet": int(w["is_wet"].sum()),
        "Rr": round(1.0 - w["O"].sum() / max(w["R"].sum(), 1e-6), 4),

        "n_days_with_fill": stats["n_days_with_fill"],
        "n_fill_leads": stats["n_fill_leads"],
        "n_fill_obs_missing": stats["n_fill_obs_missing"],
        "n_fill_arm_missing": stats["n_fill_arm_missing"],
        "fc_fallback": FC_MISSING_FALLBACK,
        "n_opt_fail": stats["n_opt_fail"],
        "M": stats["M"],
        "elapsed_s": round(elapsed, 1),
    }

def dump_params_snapshot():

    snap = {}
    for k, v in vars(CFG).items():
        if not k.isupper():
            continue
        if isinstance(v, Path):
            snap[k] = str(v)
        elif isinstance(v, (list, dict, str, int, float, bool)):
            snap[k] = v
    snap["_bgr_params"] = dict(CFG.BGR_PARAMS)
    snap["_derived"] = {
        "S_G_MAX": CFG.S_G_MAX,
        "S_G0": CFG.S_G0,
        "S0_G_RATE": CFG.S0_G_RATE,
        "P_MAX": CFG.P_MAX,
        "P_IRR": CFG.P_IRR,
        "O_PENALTY": CFG.O_PENALTY,
    }
    with open(OUT_DIR / "params_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)

def main():
    problems = CFG.check(verbose=False)
    if problems:
        for p in problems:
            print(f"  [config] {p}")
        raise SystemExit("fix mpc_config.py first (run `python mpc_config.py` for details)")

    dump_params_snapshot()

    et_lookup = ETLookup()
    summary_rows = []
    monthly_rows = []
    all_filled = []
    all_dropped = []

    for city in CITIES:
        print(f"\n{'='*78}")
        print(f"[{city}]")
        print(f"{'='*78}")

        obs = load_gsod(city)
        pseudo, n_pseudo_fb = load_pseudo(city, FILL_FC_LEAD, FILL_FC_SOURCE)
        truth, filled, unfillable = build_truth(obs, pseudo)
        clim = load_climatology(obs)
        et_monthly = {m: et_lookup.get(city, m) for m in range(1, 13)}

        s1_data = {k: load_tigge(city, k) for k in FORECAST_LEADS}
        s2_data = {k: load_s2(city, k) for k in FORECAST_LEADS}

        dp_ctx = None
        if CFG.MPC_MODE == "dp":
            dp_ctx = build_dp_ctx(city, et_monthly)
            s3_data = s3_fc_from_ctx(dp_ctx)
        else:
            s3_data = {k: load_s3_shuffled(city, k) for k in FORECAST_LEADS}
        M_ens = detect_M(s3_data, CFG.ENSEMBLE_M)

        usable, dropped = build_usable_days(
            city, obs, truth, {"S1": s1_data, "S2": s2_data, "S3": s3_data})
        all_dropped.extend(dropped)

        n_pseudo = sum(1 for d in usable if d in filled)

        if unfillable:
            print(f"  [warn] {city}: {len(unfillable)} day(s) could not be filled "
                  f"from any lead source")

        for exp in EXPERIMENTS:
            t0 = time.time()
            dp_diag_rows = ([] if (dp_ctx is not None and exp != "S0") else None)

            fixed_G = perfect = None
            if exp == "S0":
                raw_fc, ensemble, fixed_G = None, False, S0_G_RATE
            elif exp == "S1":
                raw_fc, ensemble = s1_data, False
            elif exp == "S2":
                raw_fc, ensemble = s2_data, False
            elif exp == "S3":
                raw_fc, ensemble = s3_data, True
            elif exp == "S4":
                raw_fc, ensemble, perfect = None, False, True
            else:
                raise ValueError(f"unknown experiment arm: {exp}")

            df, stats = run_one_experiment(
                city=city, exp_name=exp, truth=truth, filled=filled,
                raw_fc=raw_fc, ensemble=ensemble, M=M_ens, clim=clim,
                et_monthly=et_monthly, usable=usable,
                fixed_G=fixed_G, perfect=perfect,
                dp_ctx=dp_ctx, dp_diag=dp_diag_rows,
                dp_analytic=(exp == "S3"),
            )
            df.to_csv(OUT_DIR / f"{city}_{exp}.csv",
                      index=False, encoding="utf-8-sig")

            if dp_diag_rows and CFG.DP_WRITE_DIAGNOSTICS:
                diag_dir = OUT_DIR / "dp_diagnostics"
                diag_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(dp_diag_rows).to_csv(
                    diag_dir / f"{city}_{exp}_dpdiag.csv",
                    index=False, encoding="utf-8-sig")
                ovf_rows, ovf_stats = dp_overflow_check(
                    df, truth, et_monthly, city)
                if ovf_rows:
                    pd.DataFrame(ovf_rows).to_csv(
                        diag_dir / f"{city}_{exp}_dump_check.csv",
                        index=False, encoding="utf-8-sig")

            summary_rows.append(summarize(
                df, stats, city, exp, time.time() - t0,
                n_usable=len(usable), n_dropped=len(dropped),
                n_truth_pseudo=n_pseudo))

            g = df.groupby(df["date"].dt.month)
            for mo, sub in g:
                monthly_rows.append({
                    "city": city, "exp": exp, "month": int(mo),
                    "n_days": len(sub),
                    "sum_B": round(sub["B_t"].sum(), 2),
                    "B_per_day": round(sub["B_t"].mean(), 3),
                    "sum_G": round(sub["G_act"].sum(), 2),
                    "sum_O": round(sub["O"].sum(), 2),
                    "sum_I_r": round(sub["I_r"].sum(), 2),
                    "sum_R": round(sub["R"].sum(), 2),
                    "n_wet": int(sub["is_wet"].sum()),
                })

            if exp != "S0" and stats["n_days_with_fill"]:
                for d in df.loc[df["fc_fill_leads"] > 0, "date"]:
                    all_filled.append({"city": city, "exp": exp, "date": d})

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(monthly_rows).to_csv(OUT_DIR / "summary_by_month.csv",
                                      index=False, encoding="utf-8-sig")

    if WRITE_FILLED_DAYS and all_filled:
        fd = pd.DataFrame(all_filled)
        fd.to_csv(OUT_DIR / "filled_days.csv", index=False, encoding="utf-8-sig")

    if all_dropped:
        pd.DataFrame(all_dropped).to_csv(OUT_DIR / "dropped_days.csv",
                                         index=False, encoding="utf-8-sig")

    print(f"\n{'='*78}")
    print(f"{len(CITIES)} cities x {len(EXPERIMENTS)} arms -> {OUT_DIR}")
    print(f"{'='*78}")

    cols = ["city", "exp", "n_days", "sum_B", "B_per_day", "sum_G", "sum_O",
            "sum_I_r", "sum_R", "n_wet", "Rr", "n_days_with_fill"]
    print(summary[cols].to_string(index=False))

if __name__ == "__main__":
    main()
