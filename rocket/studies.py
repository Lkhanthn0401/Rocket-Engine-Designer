"""Trade studies: mixture ratio and chamber pressure."""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd

from .engine import EngineSpec, design
from .optimise import optimise_channels
from .thermo import Combustion


def mixture_ratio_sweep(fuel="CH4", pc=7e6, eps=12.4, ofs=np.arange(2.4, 4.41, 0.2)):
    rows = []
    for of in ofs:
        c = Combustion(fuel, float(of), pc)
        p = c.performance(eps)
        rows.append({"OF": round(float(of), 2), "Tc_K": c.T_c, "cstar_mps": c.cstar, "Isp_sl_ideal_s": p["isp"],
                     "Isp_vac_ideal_s": p["isp_vac"]})
    return pd.DataFrame(rows)


def chamber_pressure_sweep(spec=EngineSpec(), pcs=(50e5, 70e5, 100e5, 150e5, 200e5)):
    rows = []
    for pc in pcs:
        e = design(replace(spec, pc=pc))
        df, best = optimise_channels(e)
        hot = df.max_wall_T_K.replace(np.inf, np.nan)
        r = {"pc_bar": pc / 1e5, "Isp_sl_s": e.isp_sl, "Isp_vac_s": e.isp_vac, "eps": e.eps, "Dt_mm": 2e3 * e.rt,
             "coolable": best is not None, "coolest_design_wall_K": float(hot.min())}
        if best:
            ch, c, _ = best
            r.update({"n_channels": ch.n, "height_mm": ch.height * 1e3, "wall_T_K": c["max_wall_T_K"],
                      "throat_heat_flux_MW_m2": c["max_heat_flux_MW_m2"], "coolant_dp_bar": c["coolant_dp_bar"],
                      "pump_outlet_bar": c["pump_outlet_needed_bar"]})
        rows.append(r)
        print(r, flush=True)
    return pd.DataFrame(rows)


GRCOP42 = dict(name="GRCop-42 (NASA copper alloy)", k=300.0, yield_hot=200e6, t_max=950.0)


def high_pressure_fixes(pc=150e5, spec=EngineSpec()):
    """What would make a 150 bar chamber coolable? Thinner wall, a better alloy, or both."""
    from .cooling import Channels, Material
    e = design(replace(spec, pc=pc))
    rows = []
    for label, wall, mat, budget in [("Baseline: CuCrZr, 0.8 mm wall", 0.8e-3, Material(), 0.25),
                                     ("Thinner wall: CuCrZr, 0.6 mm", 0.6e-3, Material(), 0.25),
                                     ("Better alloy: GRCop-42, 0.8 mm", 0.8e-3, Material(**GRCOP42), 0.25),
                                     ("Both: GRCop-42, 0.6 mm", 0.6e-3, Material(**GRCOP42), 0.25),
                                     ("Both + pump allowed 50% of pc for cooling", 0.6e-3, Material(**GRCOP42), 0.50)]:
        df, best = optimise_channels(e, Channels(wall=wall), mat=mat, dp_budget_frac=budget, n_grid=(90, 105, 120, 135),
                                     h_grid=(2.0e-3, 2.5e-3, 3.0e-3, 3.5e-3))   # finer grid around the small throat
        r = {"option": label, "coolable": best is not None,
             "coolest_wall_K": float(df.max_wall_T_K.replace(np.inf, np.nan).min()), "limit_K": mat.t_max,
             "dp_budget_bar": budget * pc / 1e5}
        if best:
            r.update({"n_channels": best[0].n, "height_mm": best[0].height * 1e3, "wall_T_K": best[1]["max_wall_T_K"],
                      "coolant_dp_bar": best[1]["coolant_dp_bar"]})
        rows.append(r)
        print(r, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    mixture_ratio_sweep().round(2).to_csv("results/mixture_ratio_sweep.csv", index=False)
    chamber_pressure_sweep().round(2).to_csv("results/chamber_pressure_sweep.csv", index=False)
    high_pressure_fixes().round(1).to_csv("results/high_pressure_fixes.csv", index=False)
    print("DONE")
