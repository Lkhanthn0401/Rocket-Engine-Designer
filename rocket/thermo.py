"""
Combustion and nozzle-flow thermochemistry, the same method as NASA CEA's
rocket problem (Gordon & McBride 1994): equilibrium combustion at constant
pressure and enthalpy, then isentropic expansion with shifting equilibrium.

Chemistry: Cantera with the GRI-Mech 3.0 species set (CH4, H2, O2 and their
products). Propellants enter as cryogenic liquids, so their heat of
vaporisation and sensible heat are subtracted using CoolProp.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import warnings

import cantera as ct

# GRI-Mech polynomials are fitted to 3000-3500 K; chamber temperatures are slightly above
# for some species. The small extrapolation is accepted (see README limitations).
warnings.filterwarnings("ignore", message=".*outside valid range.*")
import numpy as np
from CoolProp.CoolProp import PropsSI

FUELS = {"CH4": "Methane", "H2": "Hydrogen"}
P_ATM = 101_325.0


@lru_cache(maxsize=None)
def _liquid_enthalpy_deficit(species):
    """J/kg: enthalpy of the gas at 298.15 K, 1 atm minus the saturated liquid at 1 atm."""
    fluid = {"O2": "Oxygen", **FUELS}[species]
    h_gas = PropsSI("H", "T", 298.15, "P", P_ATM, fluid)
    h_liq = PropsSI("H", "P", P_ATM, "Q", 0, fluid)
    return h_gas - h_liq


@dataclass
class Station:
    p: float          # Pa
    T: float          # K
    h: float          # J/kg
    rho: float        # kg/m3
    v: float          # m/s
    gamma_f: float    # frozen gamma
    mw: float         # kg/kmol
    cp_f: float       # frozen cp, J/kg K
    a_f: float        # frozen speed of sound

    @property
    def mass_flux(self):
        return self.rho * self.v

    @property
    def mach(self):
        return self.v / self.a_f if self.a_f > 0 else 0.0


class Combustion:
    """Equilibrium combustion of liquid oxygen with CH4 or H2 at chamber pressure pc (Pa)."""

    def __init__(self, fuel="CH4", of=3.4, pc=7e6):
        self.fuel, self.of, self.pc = fuel, of, pc
        g = ct.Solution("gri30.yaml")
        y = {fuel: 1.0 / (1.0 + of), "O2": of / (1.0 + of)}
        g.TPY = 298.15, pc, y
        h0 = g.enthalpy_mass - (y[fuel] * _liquid_enthalpy_deficit(fuel) + y["O2"] * _liquid_enthalpy_deficit("O2"))
        # equilibrium temperature whose enthalpy equals the reactants' (adiabatic flame)
        from scipy.optimize import brentq

        def dh(T):
            g.TPY = T, pc, y
            g.equilibrate("TP")
            return g.enthalpy_mass - h0
        T = brentq(dh, 1000.0, 5000.0, xtol=0.01)
        dh(T)
        self.gas = g
        self.h_c, self.s_c = g.enthalpy_mass, g.entropy_mass
        self.T_c, self.mw_c = g.T, g.mean_molecular_weight
        self.gamma_c = g.cp_mass / g.cv_mass
        self.y_c = g.Y.copy()

    def state(self, p):
        """Shifting-equilibrium isentropic expansion to pressure p."""
        g = self.gas
        g.SPY = self.s_c, p, self.y_c
        g.equilibrate("SP")
        v = np.sqrt(max(2 * (self.h_c - g.enthalpy_mass), 0.0))
        gf = g.cp_mass / g.cv_mass
        return Station(p, g.T, g.enthalpy_mass, g.density, v, gf, g.mean_molecular_weight, g.cp_mass,
                       float(np.sqrt(gf * ct.gas_constant / g.mean_molecular_weight * g.T)))

    def transport(self, p, T=None):
        """Viscosity, conductivity, Prandtl number, cp of the gas (frozen) at the expansion state p."""
        st = self.state(p)
        g = self.gas
        g.transport_model = "mixture-averaged"
        mu, k, cp = g.viscosity, g.thermal_conductivity, g.cp_mass
        return mu, k, cp * mu / k, cp

    @lru_cache(maxsize=None)
    def throat(self):
        """Throat = maximum mass flux along the expansion."""
        def neg_flux(pr):
            return -self.state(self.pc * pr).mass_flux
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(neg_flux, bounds=(0.45, 0.70), method="bounded", options={"xatol": 1e-5})
        return self.state(self.pc * r.x)

    @property
    def cstar(self):
        """Characteristic velocity c* = pc / (mass flux at throat)."""
        return self.pc / self.throat().mass_flux

    def area_ratio(self, p):
        return self.throat().mass_flux / self.state(p).mass_flux

    def pressure_for_area_ratio(self, eps):
        from scipy.optimize import brentq
        return brentq(lambda pr: self.area_ratio(self.pc * pr) - eps, 1e-6, 0.4, xtol=1e-9)  * self.pc

    def performance(self, eps, p_amb=P_ATM):
        """Ideal thrust coefficient and specific impulse (s) at area ratio eps."""
        pe = self.pressure_for_area_ratio(eps)
        e = self.state(pe)
        cf_vac = e.v / self.cstar + pe * eps / self.pc
        cf = cf_vac - p_amb * eps / self.pc
        g0 = 9.80665
        return {"pe": pe, "Te": e.T, "ve": e.v, "cf": cf, "cf_vac": cf_vac,
                "isp": cf * self.cstar / g0, "isp_vac": cf_vac * self.cstar / g0}
