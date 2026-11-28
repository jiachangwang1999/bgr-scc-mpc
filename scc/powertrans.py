# -*- coding: utf-8 -*-

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

LAM_MIN = 0.05
LAM_MAX = 2.0

_Z_TINY = 1e-12

def power_forward(z, lam):

    z = np.asarray(z, dtype=float)
    z = np.clip(z, 0.0, None)
    return np.power(z, lam)

def power_inverse(y_hat, lam):

    y_hat = np.asarray(y_hat, dtype=float)
    y_hat = np.clip(y_hat, 0.0, None)
    return np.power(y_hat, 1.0 / lam)

def _neg_log_lik(params, z, z_c):

    log_lam, mu, log_sigma = params
    lam = float(np.exp(log_lam))
    sigma = float(np.exp(log_sigma))

    if sigma <= 1e-12:
        return 1e10
    if lam < LAM_MIN or lam > LAM_MAX:
        return 1e10

    wet = z > z_c
    dry = ~wet

    ll = 0.0
    if wet.sum() > 0:
        zw = z[wet]
        z_hat = np.power(zw, lam)

        log_jac = np.log(lam) + (lam - 1.0) * np.log(np.clip(zw, _Z_TINY, None))
        ll += float(np.sum(norm.logpdf(z_hat, mu, sigma) + log_jac))
    if dry.sum() > 0:
        z_c_hat = float(np.power(z_c, lam))
        ll += float(dry.sum() * norm.logcdf(z_c_hat, mu, sigma))

    if not np.isfinite(ll):
        return 1e10
    return -ll

def fit_power(z, z_c=0.01, verbose=False, n_starts=6):
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) == 0:
        raise ValueError("Empty data series")
    if float(np.max(z)) <= 0:
        raise ValueError("All values are zero")

    wet0 = z[z > z_c]
    if len(wet0) == 0:
        raise ValueError("No wet values above censoring threshold")

    all_starts = [0.5, 0.3, 0.7, 0.2, 0.35, 0.15]
    starts = all_starts[:n_starts]

    best = None
    best_fun = np.inf
    start_nlls = []
    n_failed = 0

    for lam0 in starts:
        lam0 = float(np.clip(lam0, LAM_MIN * 1.01, LAM_MAX * 0.99))
        try:
            z_hat0 = power_forward(wet0, lam0)
            mu0 = float(np.mean(z_hat0))
            sigma0 = max(float(np.std(z_hat0)), 1e-3)
        except Exception:
            mu0, sigma0 = 1.0, 1.0

        x0 = np.array([np.log(lam0), mu0, np.log(sigma0)])

        res = minimize(
            _neg_log_lik, x0, args=(z, z_c),
            method='Nelder-Mead',
            options={'xatol': 1e-7, 'fatol': 1e-7, 'maxiter': 8000},
        )
        nll = float(res.fun)
        start_nlls.append(nll)

        if verbose:
            ok = "ok" if res.success else "fail"
            print(f"    start lam0={lam0:.2f} -> nll={nll:.2f} {ok}")

        if nll < best_fun:
            best_fun = nll
            best = res
        if not res.success:
            n_failed += 1

    lam = float(np.exp(best.x[0]))
    lam = float(np.clip(lam, LAM_MIN, LAM_MAX))
    mu = float(best.x[1])
    sigma = float(np.exp(best.x[2]))

    start_nlls_arr = np.array(start_nlls)
    nll_spread = float(start_nlls_arr.max() - start_nlls_arr.min())

    if verbose:
        print(f"    best nll={best_fun:.2f}, "
              f"start nll range={start_nlls_arr.min():.2f}~{start_nlls_arr.max():.2f} "
              f"(spread={nll_spread:.2f})")

    return {
        'kind': 'power',
        'lam': lam, 'c': 0.0,
        'mu': mu, 'sigma': sigma,
        'z_c': float(z_c), 'n': len(z),
        'nll': best_fun,
        'n_starts_used': len(starts),
        'n_starts_failed': n_failed,
        'start_nll_spread': nll_spread,
        'start_nlls': start_nlls,
    }

class PowerTransform:
    kind = 'power'

    def __init__(self, lam, mu, sigma, z_c, c=0.0, eps=0.0,
                 n=None, nll=None, start_nll_spread=None):
        self.lam = float(lam)
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.z_c = float(z_c)
        self.c = float(c)
        self.eps = float(eps)
        self.n = n
        self.nll = nll
        self.start_nll_spread = start_nll_spread
        self.z_hat_c = float(np.power(self.z_c, self.lam))

    @classmethod
    def fit(cls, z, z_c=0.01, verbose=False, n_starts=6):
        p = fit_power(z, z_c=z_c, verbose=verbose, n_starts=n_starts)
        return cls(lam=p['lam'], mu=p['mu'], sigma=p['sigma'], z_c=p['z_c'],
                   c=p['c'], n=p['n'], nll=p['nll'],
                   start_nll_spread=p['start_nll_spread'])

    def transform(self, z):
        return power_forward(z, self.lam)

    def inverse(self, y_hat):
        return power_inverse(y_hat, self.lam)

    def inverse_clipped(self, y_hat):
        return np.clip(self.inverse(y_hat), 0.0, None)

    def __repr__(self):
        return (f"PowerTransform(lam={self.lam:.4f}, mu={self.mu:.4f}, "
                f"sigma={self.sigma:.4f}, z_c={self.z_c})")
