# -*- coding: utf-8 -*-
"""
logsinh.py
Log-sinh transformation for SCC.

Changes:
- _log_sinh clips upper bound at 700 to avoid sinh overflow.
- lam is constrained to <= 2.0 inside the likelihood (not just at init).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

LAM_MAX = 2.0

def _log_sinh(x):
    x = np.asarray(x, dtype=float)
    x_safe = np.clip(x, 1e-12, 700.0)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        return np.where(
            x > 20,
            x - np.log(2.0),
            np.log(np.sinh(x_safe))
        )

def logsinh_forward(z, eps, lam, c):
    z = np.asarray(z, dtype=float)
    arg = eps + lam * z / c
    if np.any(arg <= 0):
        raise ValueError(f"log-sinh argument must be > 0, got min={arg.min():.4g}")
    return _log_sinh(arg) / lam

def logsinh_inverse(z_hat, eps, lam, c):
    z_hat = np.asarray(z_hat, dtype=float)
    lam_z = np.clip(lam * z_hat, -700.0, 700.0)
    return (c / lam) * (np.arcsinh(np.exp(lam_z)) - eps)

def _neg_log_lik(params, z, z_c, c):
    eps, log_lam, mu, log_sigma = params
    lam = np.exp(log_lam)
    sigma = np.exp(log_sigma)

    if eps <= 1e-12 or lam <= 1e-12 or sigma <= 1e-12:
        return 1e10

    if lam > LAM_MAX:
        return 1e10

    arg = eps + lam * z / c
    if np.any(arg <= 0):
        return 1e10

    z_hat = _log_sinh(arg) / lam
    z_hat_c = float(_log_sinh(np.array([eps + lam * z_c / c]))[0] / lam)

    wet = z > z_c
    dry = ~wet

    ll = 0.0
    if wet.sum() > 0:
        coth = 1.0 / np.tanh(np.clip(arg[wet], 1e-12, 700.0))
        log_jac = np.log(coth) - np.log(c)
        ll += np.sum(log_jac + norm.logpdf(z_hat[wet], mu, sigma))
    if dry.sum() > 0:
        ll += dry.sum() * norm.logcdf(z_hat_c, mu, sigma)

    if not np.isfinite(ll):
        return 1e10
    return -ll

def fit_logsinh(z, z_c=0.01, verbose=False, n_starts=6):
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]

    if len(z) == 0:
        raise ValueError("Empty data series")
    zmax = float(np.max(z))
    if zmax <= 0:
        raise ValueError("All values are zero")

    c = zmax / 5.0

    all_starts = [
        (0.5, 1.0),
        (0.1, 1.0),
        (1.0, 1.0),
        (0.5, 2.0),
        (0.5, 0.5),
        (0.05, 0.5),
    ]
    starts = all_starts[:n_starts]

    bounds_lo = np.array([1e-10, -5.0, -50.0, -5.0])
    bounds_hi = np.array([50.0, np.log(LAM_MAX), 50.0, 5.0])

    best = None
    best_fun = np.inf
    start_nlls = []
    n_failed = 0

    for eps0, lam0 in starts:

        lam0 = min(lam0, LAM_MAX * 0.99)
        try:
            z_hat0 = logsinh_forward(z[z > z_c], eps0, lam0, c)
            mu0 = float(np.mean(z_hat0))
            sigma0 = max(float(np.std(z_hat0)), 1e-3)
        except Exception:
            mu0, sigma0 = 0.0, 1.0

        x0 = np.array([eps0, np.log(lam0), mu0, np.log(sigma0)])
        x0 = np.clip(x0, bounds_lo, bounds_hi)

        res = minimize(
            _neg_log_lik, x0, args=(z, z_c, c),
            method='Nelder-Mead',
            options={'xatol': 1e-7, 'fatol': 1e-7, 'maxiter': 8000},
        )

        nll = float(res.fun)
        start_nlls.append(nll)

        if verbose:
            ok = "ok" if res.success else "fail"
            print(f"    start eps0={eps0:.2f} lam0={lam0:.2f} -> "
                  f"nll={nll:.2f} {ok}")

        if nll < best_fun:
            best_fun = nll
            best = res
        if not res.success:
            n_failed += 1

    eps, log_lam, mu, log_sigma = best.x
    lam = float(np.exp(log_lam))
    sigma = float(np.exp(log_sigma))

    if lam > LAM_MAX:
        lam = LAM_MAX

    start_nlls_arr = np.array(start_nlls)
    nll_spread = float(start_nlls_arr.max() - start_nlls_arr.min())

    if verbose:
        print(f"    best nll={best_fun:.2f}, "
              f"start nll range={start_nlls_arr.min():.2f}~{start_nlls_arr.max():.2f} "
              f"(spread={nll_spread:.2f})")

    return {
        'eps': float(eps), 'lam': lam, 'c': c,
        'mu': float(mu), 'sigma': sigma,
        'z_c': float(z_c), 'n': len(z),
        'nll': best_fun,
        'n_starts_used': len(starts),
        'n_starts_failed': n_failed,
        'start_nll_spread': nll_spread,
        'start_nlls': start_nlls,
    }

class LogSinhTransform:
    kind = 'logsinh'

    def __init__(self, eps, lam, c, mu, sigma, z_c, n=None,
                 nll=None, start_nll_spread=None):
        self.eps = eps
        self.lam = lam
        self.c = c
        self.mu = mu
        self.sigma = sigma
        self.z_c = z_c
        self.n = n
        self.nll = nll
        self.start_nll_spread = start_nll_spread
        self.z_hat_c = float(
            _log_sinh(np.array([eps + lam * z_c / c]))[0] / lam
        )

    @classmethod
    def fit(cls, z, z_c=0.01, verbose=False, n_starts=6):
        params = fit_logsinh(z, z_c=z_c, verbose=verbose, n_starts=n_starts)
        return cls(
            eps=params['eps'], lam=params['lam'], c=params['c'],
            mu=params['mu'], sigma=params['sigma'], z_c=params['z_c'],
            n=params['n'], nll=params['nll'],
            start_nll_spread=params['start_nll_spread'],
        )

    def transform(self, z):
        return logsinh_forward(z, self.eps, self.lam, self.c)

    def inverse(self, z_hat):
        return logsinh_inverse(z_hat, self.eps, self.lam, self.c)

    def inverse_clipped(self, z_hat):
        z = self.inverse(z_hat)
        return np.clip(z, 0.0, None)

    def __repr__(self):
        return (f"LogSinhTransform(eps={self.eps:.4f}, lam={self.lam:.4f}, "
                f"c={self.c:.3f}, mu={self.mu:.4f}, sigma={self.sigma:.4f}, "
                f"z_c={self.z_c})")
