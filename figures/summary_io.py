# -*- coding: utf-8 -*-
"""Read the run summary written by ``mpc/run_experiments.py``.

A run stores one ``summary.csv`` holding one row per (city, experiment), with a
``city`` column. Runs made before the eight cities were put in a single table
have no such column; both layouts are accepted here so that the figure scripts
work either way.
"""

from pathlib import Path

import pandas as pd


def load_summary(path, city=None):
    """Return the summary table indexed by experiment name.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to ``summary.csv``.
    city : str, optional
        If the table carries a ``city`` column, keep only the rows of this city.
    """
    df = pd.read_csv(Path(path), encoding="utf-8-sig")
    if "city" in df.columns and city is not None:
        sub = df[df["city"] == city]
        if sub.empty:
            raise ValueError(f"no rows for city {city!r} in {path}")
        df = sub
    return df.set_index("exp")
