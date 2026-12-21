"""Choose the cooling-channel geometry: lowest pressure drop that keeps every limit."""
from __future__ import annotations

import itertools
from dataclasses import replace

import pandas as pd

from .cooling import Channels, Material, analyse, check, passes

N_GRID = (60, 90, 120, 150, 180)
H_GRID = (2.0e-3, 3.0e-3, 4.0e-3, 5.0e-3)


def optimise_channels(eng, base: Channels = Channels(), n_grid=N_GRID, h_grid=H_GRID, margin_K=30.0,
                      mat: Material = Material(), dp_budget_frac=0.25):
    """Grid search; a design must keep every limit AND stay margin_K below the wall-temperature limit."""
    rows, best = [], None
    for n, h in itertools.product(n_grid, h_grid):
        ch = replace(base, n=n, height=h)
        res = analyse(eng, ch, mat)
        c = check(res, eng, dp_budget_frac=dp_budget_frac)
        ok = passes(c) and c["max_wall_T_K"] <= res["material"].t_max - margin_K
        rows.append({"n_channels": n, "height_mm": h * 1e3, "pass": ok, **c})
        if ok and (best is None or c["coolant_dp_bar"] < best[1]["coolant_dp_bar"]):
            best = (ch, c, res)
    return pd.DataFrame(rows), best
