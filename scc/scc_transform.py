# -*- coding: utf-8 -*-

import os
import json
from pathlib import Path

from logsinh import LogSinhTransform
from powertrans import PowerTransform

DATA_DIR = Path(os.environ.get("MPC_DATA_DIR",
                        str(Path(__file__).resolve().parents[1] / "data")))

def scc_root():

    return Path(os.environ.get("SCC_ROOT", str(DATA_DIR / "scc")))

def transform_kind():

    k = os.environ.get("SCC_TRANSFORM", "power").strip().lower()
    if k not in ("logsinh", "power"):
        raise ValueError(f"SCC_TRANSFORM supports only logsinh / power, got {k!r}")
    return k

def make_transform_fit(z, z_c=0.01, verbose=False, n_starts=6):

    if transform_kind() == "power":
        return PowerTransform.fit(z, z_c=z_c, verbose=verbose, n_starts=n_starts)
    return LogSinhTransform.fit(z, z_c=z_c, verbose=verbose, n_starts=n_starts)

def load_transform(path):

    path = Path(path)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    kind = d.get("kind", "logsinh")
    if kind == "power":
        return PowerTransform(
            lam=d["lam"], mu=d["mu"], sigma=d["sigma"], z_c=d["z_c"],
            c=d.get("c", 0.0), n=d.get("n"), nll=d.get("nll"),
            start_nll_spread=d.get("start_nll_spread"),
        )
    return LogSinhTransform(
        eps=d["eps"], lam=d["lam"], c=d["c"],
        mu=d["mu"], sigma=d["sigma"], z_c=d["z_c"],
        n=d.get("n"), nll=d.get("nll"),
        start_nll_spread=d.get("start_nll_spread"),
    )

def transform_to_dict(tr):

    kind = getattr(tr, "kind", "logsinh")
    d = {
        "kind": kind,
        "lam": tr.lam, "mu": tr.mu, "sigma": tr.sigma,
        "z_c": tr.z_c, "n": tr.n, "nll": tr.nll,
        "start_nll_spread": tr.start_nll_spread,
    }
    if kind == "power":
        d["c"] = getattr(tr, "c", 0.0)
    else:
        d["eps"] = tr.eps
        d["c"] = tr.c
    return d
