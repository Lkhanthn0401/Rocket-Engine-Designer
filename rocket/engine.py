"""Size a thrust chamber from thrust, chamber pressure, mixture ratio and exit pressure."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .geometry import build_contour, rao_angles
from .thermo import P_ATM, Combustion

G0 = 9.80665


@dataclass
class EngineSpec:
    thrust: float = 100e3            # N at the design ambient pressure
    pc: float = 7e6                  # Pa
    of: float = 3.4
    fuel: str = "CH4"
    pe: float = 0.8e5                # design exit pressure, Pa
    p_amb: float = P_ATM             # design ambient (sea level)
    eta_cstar: float = 0.98          # combustion efficiency
    contraction: float = 4.0
    l_star: float = 1.0              # m, typical for LOX/CH4
    bell_frac: float = 0.8


@dataclass
class Engine:
    spec: EngineSpec
    comb: Combustion
    eps: float
    rt: float
    mdot: float
    mdot_fuel: float
    mdot_ox: float
    cstar: float
    cf: float
    isp_sl: float
    isp_vac: float
    lam: float
    contour: object = field(repr=False)

    def summary(self):
        s, c = self.spec, self.contour
        return {"thrust_kN": s.thrust / 1e3, "pc_bar": s.pc / 1e5, "OF": s.of, "Tc_K": self.comb.T_c,
                "cstar_mps": self.cstar, "eps": self.eps, "Isp_sl_s": self.isp_sl, "Isp_vac_s": self.isp_vac,
                "mdot_kgps": self.mdot, "Dt_mm": 2e3 * self.rt, "De_mm": 2e3 * self.rt * np.sqrt(self.eps),
                "Dc_mm": 2e3 * c.rc, "L_total_mm": 1e3 * (c.x[-1] - c.x[0])}


def divergence_factor(eps):
    """Bell-nozzle divergence efficiency: lambda = (1 + cos(theta_e)) / 2 using the exit angle."""
    _, te = rao_angles(eps)
    return (1 + np.cos(te)) / 2


def design(spec: EngineSpec = EngineSpec()):
    comb = Combustion(spec.fuel, spec.of, spec.pc)
    eps = comb.area_ratio(spec.pe)
    perf = comb.performance(eps, spec.p_amb)
    lam = divergence_factor(eps)
    cstar = comb.cstar * spec.eta_cstar
    cf = lam * (perf["cf_vac"] - perf["pe"] * eps / spec.pc) + perf["pe"] * eps / spec.pc - spec.p_amb * eps / spec.pc
    cf_vac = cf + spec.p_amb * eps / spec.pc
    at = spec.thrust / (cf * spec.pc)
    rt = np.sqrt(at / np.pi)
    mdot = spec.pc * at / cstar
    contour = build_contour(rt, eps, spec.contraction, spec.l_star, bell_frac=spec.bell_frac)
    return Engine(spec, comb, eps, rt, mdot, mdot / (1 + spec.of), mdot * spec.of / (1 + spec.of), cstar, cf,
                  cf * cstar / G0, cf_vac * cstar / G0, lam, contour)
