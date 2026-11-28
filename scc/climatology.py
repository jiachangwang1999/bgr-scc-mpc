# -*- coding: utf-8 -*-
"""
climatology.py
Observation climatology for SCC.

For each month k = 1..12, estimate (mu_o(k), sigma_o(k)) from long-term
observations using censored-normal MLE (SCC paper Eqs. 3-4).

The observation series must already be log-sinh transformed with fixed
parameters (fitted on the whole climatology period).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

def fit_month_climatology(o_transformed, o_c):
    """Fit (mu_o, sigma_o) for one month by censored-normal MLE.

    Parameters
    ----------
    o_transformed : array-like
        Log-sinh transformed observations for this month.
    o_c : float
        Censoring threshold in transformed space (corresponds to y_c).

    Returns
    -------
    dict with keys: mu, sigma, n, n_wet
    """
    o = np.asarray(o_transformed, dtype=float)
    o = o[np.isfinite(o)]

    if len(o) < 10:
        return {'mu': np.nan, 'sigma': np.nan, 'n': len(o), 'n_wet': 0}

    wet = o > o_c
    dry = ~wet

    def neg_ll(params):
        mu, log_sigma = params
        sigma = float(np.exp(log_sigma))
        if sigma <= 1e-6 or sigma > 100:
            return 1e10
        ll = 0.0
        if wet.sum() > 0:
            ll += float(np.sum(norm.logpdf(o[wet], mu, sigma)))
        if dry.sum() > 0:
            ll += float(dry.sum() * norm.logcdf(o_c, mu, sigma))
        if not np.isfinite(ll):
            return 1e10
        return -ll

    mu0 = float(np.mean(o))
    sigma0 = float(np.std(o))
    if sigma0 <= 1e-6:
        sigma0 = 1.0
    x0 = np.array([mu0, np.log(sigma0)])

    res = minimize(
        neg_ll, x0, method='Nelder-Mead',
        options={'xatol': 1e-7, 'fatol': 1e-7, 'maxiter': 2000},
    )

    mu, log_sigma = res.x
    return {
        'mu': float(mu),
        'sigma': float(np.exp(log_sigma)),
        'n': int(len(o)),
        'n_wet': int(wet.sum()),
        'nll': float(res.fun),
        'success': bool(res.success),
    }

def fit_observation_climatology(obs_df, transform, o_c,
                                 time_col='DATE', value_col='PRCP_mm',
                                 start=None, end=None):
    """Fit 12 monthly climatologies.

    Parameters
    ----------
    obs_df : DataFrame
        Observation data (raw, not transformed).
    transform : LogSinhTransform
        Fitted log-sinh transform for observations.
    o_c : float
        Censoring threshold in raw space (e.g., 0.2 mm).
    time_col, value_col : str
        Column names.
    start, end : str or Timestamp
        Climatology period.

    Returns
    -------
    DataFrame with columns: month, mu, sigma, n, n_wet, nll, success
    """
    df = obs_df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    if start is not None:
        df = df[df[time_col] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df[time_col] <= pd.Timestamp(end)]
    df = df.dropna(subset=[value_col]).reset_index(drop=True)

    raw = df[value_col].values
    o_transformed = transform.transform(raw)
    o_c_transformed = float(transform.transform(np.array([o_c]))[0])
    month = df[time_col].dt.month.values

    rows = []
    for k in range(1, 13):
        mask = month == k
        params = fit_month_climatology(o_transformed[mask], o_c_transformed)
        params['month'] = k
        rows.append(params)

    out = pd.DataFrame(rows)
    out = out[['month', 'mu', 'sigma', 'n', 'n_wet', 'nll', 'success']]
    return out
