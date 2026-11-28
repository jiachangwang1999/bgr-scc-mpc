# -*- coding: utf-8 -*-
"""
scc_fit.py
Step 2 of SCC: fit forecast log-sinh transform + SCC 5-parameter model.

Changes:
- _unpack clips logit_r to [-50, 50] before exp.
- Case 4 has numerical guards against overflow in sigma_f_k^2 / sigma_o_k^2.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal

# Parameterization

def _unpack(theta):
    a = float(theta[0])
    b = float(np.exp(theta[1]))
    c = float(np.exp(theta[2]))
    d = float(np.exp(theta[3]))
    z = float(np.clip(theta[4], -50.0, 50.0))
    r = float(1.0 / (1.0 + np.exp(-z)))
    return a, b, c, d, r

def _pack(a, b, c, d, r):
    eps = 1e-8
    return np.array([
        a,
        np.log(max(b, eps)),
        np.log(max(c, eps)),
        np.log(max(d, eps)),
        np.log(max(r, eps) / max(1.0 - r, eps)),
    ])

# Negative log-likelihood

def _neg_log_lik_scc(theta, f, o, month, mu_o_by_month, sigma_o_by_month,
                     f_c, o_c):
    a, b, c, d, r = _unpack(theta)
    if r < 0 or r > 1:
        return 1e10

    mu_o_k = mu_o_by_month[month]
    sigma_o_k = sigma_o_by_month[month]
    mu_f_k = a + b * mu_o_k
    sigma_f_k = c + d * sigma_o_k

    if np.any(sigma_f_k <= 1e-8) or np.any(sigma_o_k <= 1e-8):
        return 1e10

    one_minus_r2 = 1.0 - r * r
    if one_minus_r2 <= 1e-8:
        return 1e10

    wet_f = f > f_c
    wet_o = o > o_c

    ll = 0.0

    # Case 1: both wet
    m = wet_f & wet_o
    if m.any():
        z_f = (f[m] - mu_f_k[m]) / sigma_f_k[m]
        z_o = (o[m] - mu_o_k[m]) / sigma_o_k[m]
        quad = (z_f * z_f - 2.0 * r * z_f * z_o + z_o * z_o) / one_minus_r2
        log_pdf = (-np.log(2.0 * np.pi)
                   - np.log(sigma_f_k[m]) - np.log(sigma_o_k[m])
                   - 0.5 * np.log(one_minus_r2)
                   - 0.5 * quad)
        ll += float(np.sum(log_pdf))

    # Case 2: f wet, o dry
    m = wet_f & (~wet_o)
    if m.any():
        mu_o_cond = mu_o_k[m] + r * (sigma_o_k[m] / sigma_f_k[m]) * (f[m] - mu_f_k[m])
        sigma_o_cond = np.sqrt(one_minus_r2) * sigma_o_k[m]
        log_cdf_o = norm.logcdf(o_c, loc=mu_o_cond, scale=sigma_o_cond)
        log_pdf_f = norm.logpdf(f[m], loc=mu_f_k[m], scale=sigma_f_k[m])
        ll += float(np.sum(log_cdf_o + log_pdf_f))

    # Case 3: f dry, o wet
    m = (~wet_f) & wet_o
    if m.any():
        mu_f_cond = mu_f_k[m] + r * (sigma_f_k[m] / sigma_o_k[m]) * (o[m] - mu_o_k[m])
        sigma_f_cond = np.sqrt(one_minus_r2) * sigma_f_k[m]
        log_cdf_f = norm.logcdf(f_c, loc=mu_f_cond, scale=sigma_f_cond)
        log_pdf_o = norm.logpdf(o[m], loc=mu_o_k[m], scale=sigma_o_k[m])
        ll += float(np.sum(log_cdf_f + log_pdf_o))

    # Case 4: both dry
    m = (~wet_f) & (~wet_o)
    if m.any():
        counts = np.bincount(month[m], minlength=13)
        for k in range(1, 13):
            n_k = int(counts[k])
            if n_k == 0:
                continue
            mu_f_k_ = a + b * mu_o_by_month[k]
            sigma_f_k_ = c + d * sigma_o_by_month[k]
            mu_o_k_ = mu_o_by_month[k]
            sigma_o_k_ = sigma_o_by_month[k]

            if sigma_f_k_ <= 1e-8 or sigma_o_k_ <= 1e-8:
                return 1e10
            if not np.isfinite(sigma_f_k_) or sigma_f_k_ > 1e6:
                return 1e10
            if not np.isfinite(sigma_o_k_) or sigma_o_k_ > 1e6:
                return 1e10

            mean = [mu_f_k_, mu_o_k_]
            cov = [[sigma_f_k_ ** 2, r * sigma_f_k_ * sigma_o_k_],
                   [r * sigma_f_k_ * sigma_o_k_, sigma_o_k_ ** 2]]
            try:
                p = float(multivariate_normal(mean=mean, cov=cov).cdf([f_c, o_c]))
            except Exception:
                return 1e10
            p = max(p, 1e-300)
            ll += n_k * np.log(p)

    if not np.isfinite(ll):
        return 1e10
    return -ll

# Fitting

def fit_scc_params(f, o, month, mu_o_by_month, sigma_o_by_month,
                   f_c, o_c, verbose=False, n_starts=5):
    """Fit SCC 5 params by censored bivariate-normal MLE."""
    all_starts = [
        _pack(0.0, 1.0, 0.1, 1.0, 0.3),
        _pack(0.0, 1.0, 0.5, 1.0, 0.3),
        _pack(1.0, 1.0, 0.1, 1.0, 0.5),
        _pack(-1.0, 1.0, 0.1, 1.0, 0.2),
        _pack(0.0, 0.5, 0.1, 1.0, 0.3),
    ]
    starts = all_starts[:n_starts]

    best = None
    best_fun = np.inf
    start_nlls = []

    for i, x0 in enumerate(starts):
        res = minimize(
            _neg_log_lik_scc, x0,
            args=(f, o, month, mu_o_by_month, sigma_o_by_month, f_c, o_c),
            method='Nelder-Mead',
            options={'xatol': 1e-6, 'fatol': 1e-6, 'maxiter': 8000},
        )
        nll = float(res.fun)
        start_nlls.append(nll)
        if verbose:
            print(f"    start {i+1}: nll={nll:.2f}  success={res.success}")
        if nll < best_fun:
            best_fun = nll
            best = res

    a, b, c, d, r = _unpack(best.x)
    return {
        'a': float(a), 'b': float(b), 'c': float(c), 'd': float(d), 'r': float(r),
        'nll': float(best_fun),
        'n': int(len(f)),
        'nll_spread': float(max(start_nlls) - min(start_nlls)),
        'start_nlls': [float(x) for x in start_nlls],
        'success': bool(best.success),
    }
