"""
Regenerative cooling: the fuel flows through milled channels in a copper
liner, from the nozzle exit toward the injector, absorbing the heat that
would otherwise melt the wall.

Gas side    : Bartz (1957) correlation with the sigma property correction
Wall        : 1-D conduction through the hot wall; ribs treated as fins
Coolant side: Gnielinski (1976) correlation, real-fluid methane properties (CoolProp)
Pressure    : Darcy friction with Haaland's roughness formula
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from CoolProp.CoolProp import PropsSI


@dataclass
class Material:
    name: str = "CuCrZr (copper alloy)"
    k: float = 320.0            # W/m K
    E: float = 110e9            # Pa
    alpha: float = 17.5e-6      # 1/K
    nu: float = 0.33
    yield_hot: float = 200e6    # Pa, assumed yield near the design wall temperature
    t_max: float = 800.0        # K, hot-wall design limit (softening of the alloy)


@dataclass
class Channels:
    n: int = 120                 # number of channels
    height: float = 3.0e-3       # m
    rib: float = 1.0e-3          # m, rib (land) thickness
    wall: float = 0.8e-3         # m, hot-wall thickness
    roughness: float = 6e-6      # m
    min_width: float = 0.8e-3    # m, manufacturable minimum


def _gas_table(eng, n=60):
    """Area ratio, Mach, gamma, static pressure on both branches of the nozzle flow."""
    comb = eng.comb
    pt = comb.throat().p
    rows = []
    for p in np.concatenate([np.geomspace(comb.pc * 0.9995, pt * 1.0005, n // 2),
                             np.geomspace(pt * 0.9995, comb.pressure_for_area_ratio(eng.eps * 1.02), n)]):
        st = comb.state(p)
        rows.append((p, comb.area_ratio(p), st.mach, st.gamma_f, p >= pt))
    a = np.array(rows, dtype=float)
    return a


def _branch_interp(table, eps, subsonic, col):
    m = table[:, 4] == (1.0 if subsonic else 0.0)
    t = table[m]
    o = np.argsort(t[:, 1])
    return np.interp(eps, t[o, 1], t[o, col])


def _haaland(re, rel_rough):
    if re < 2300:
        return 64 / max(re, 1)
    return (-1.8 * np.log10((rel_rough / 3.7) ** 1.11 + 6.9 / re)) ** -2


def gnielinski(re, pr, f):
    return (f / 8) * (re - 1000) * pr / (1 + 12.7 * np.sqrt(f / 8) * (pr ** (2 / 3) - 1))


def analyse(eng, ch: Channels = Channels(), mat: Material = Material(), t_in=120.0, p_in=None,
            coolant="Methane", iterations=3):
    """March the coolant from nozzle exit to injector. Returns a dict of arrays along x."""
    c, comb, spec = eng.contour, eng.comb, eng.spec
    if p_in is None:
        p_in = 1.45 * spec.pc               # injector drop (20%) + a typical cooling-jacket drop
    tbl = _gas_table(eng)
    mu0, k0, pr0, cp0 = comb.transport(spec.pc * 0.999)
    T0 = comb.T_c
    dt = 2 * eng.rt
    rcurv = c.curvature_radius_throat()

    x, r = c.x[::-1], c.r[::-1]                           # coolant flows from exit to injector
    eps = (r / eng.rt) ** 2
    sub = x < 0
    mach = np.where(sub, [_branch_interp(tbl, e, True, 2) for e in eps], [_branch_interp(tbl, e, False, 2) for e in eps])
    gam = np.where(sub, [_branch_interp(tbl, e, True, 3) for e in eps], [_branch_interp(tbl, e, False, 3) for e in eps])
    p_gas = np.where(sub, [_branch_interp(tbl, e, True, 0) for e in eps], [_branch_interp(tbl, e, False, 0) for e in eps])
    f_m = 1 + (gam - 1) / 2 * mach ** 2
    t_aw = T0 * (1 + pr0 ** (1 / 3) * (gam - 1) / 2 * mach ** 2) / f_m
    hg0 = (0.026 / dt ** 0.2 * mu0 ** 0.2 * cp0 / pr0 ** 0.6 * (spec.pc / eng.cstar) ** 0.8
           * (dt / rcurv) ** 0.1 * (1 / eps) ** 0.9)

    ds = np.hypot(np.diff(x), np.diff(r))
    ds = np.append(ds[0], ds)
    h_b = PropsSI("H", "T", t_in, "P", p_in, coolant)
    p_b = p_in
    out = {k: np.zeros(len(x)) for k in ["T_wg", "T_wc", "T_b", "p_b", "q", "h_g", "h_c", "w", "v", "dp_bend_MPa",
                                          "sig_p", "sig_th", "Re", "n_ch"]}
    for i in range(len(x)):
        # channels bifurcate (split in two) where the hot wall between ribs would be
        # over-stressed by the coolant pressure: w_allow = t * sqrt(2 sigma_allow / dp)
        dpres = max(p_b - _branch_interp(tbl, eps[i], bool(sub[i]), 0), 1.0)
        w_allow = ch.wall * np.sqrt(2 * (mat.yield_hot / 1.4) * 0.9 / dpres)
        n_loc = ch.n
        while 2 * np.pi * (r[i] + ch.wall) / n_loc - ch.rib > w_allow:
            n_loc *= 2
        w = max(2 * np.pi * (r[i] + ch.wall) / n_loc - ch.rib, 1e-5)
        mdot_c = eng.mdot_fuel / n_loc
        dh = 4 * w * ch.height / (2 * (w + ch.height))
        if p_b < 0.3 * p_in:                               # channels far too small: pressure collapses
            for k in ("T_wg", "sig_p"):
                out[k][i:] = np.inf
            out["w"][i:] = w
            break
        T_b = PropsSI("T", "H", h_b, "P", p_b, coolant)
        rho = PropsSI("D", "H", h_b, "P", p_b, coolant)
        mu = PropsSI("V", "H", h_b, "P", p_b, coolant)
        kc = PropsSI("L", "H", h_b, "P", p_b, coolant)
        cpc = PropsSI("C", "H", h_b, "P", p_b, coolant)
        v = mdot_c / (rho * w * ch.height)
        re = rho * v * dh / mu
        prc = cpc * mu / kc
        f = _haaland(re, ch.roughness / dh)
        T_wg = 600.0
        for _ in range(iterations + 3):
            sigma = 1 / ((0.5 * T_wg / T0 * f_m[i] + 0.5) ** 0.68 * f_m[i] ** 0.12)
            hg = hg0[i] * sigma
            nu = gnielinski(re, prc, f)
            hc = nu * kc / dh
            mfin = np.sqrt(2 * hc / (mat.k * ch.rib))
            eta = np.tanh(mfin * ch.height) / (mfin * ch.height)
            hc_eff = hc * (w + 2 * eta * ch.height) / (w + ch.rib)
            q = (t_aw[i] - T_b) / (1 / hg + ch.wall / mat.k + 1 / hc_eff)
            T_wg = t_aw[i] - q / hg
        T_wc = T_wg - q * ch.wall / mat.k
        dpres = p_b - p_gas[i]
        out["T_wg"][i], out["T_wc"][i], out["T_b"][i], out["p_b"][i] = T_wg, T_wc, T_b, p_b
        out["q"][i], out["h_g"][i], out["h_c"][i], out["w"][i], out["v"][i], out["Re"][i] = q, hg, hc, w, v, re
        out["n_ch"][i] = n_loc
        out["sig_p"][i] = 0.5 * dpres * (w / ch.wall) ** 2           # ligament bending (clamped plate strip)
        out["sig_th"][i] = mat.E * mat.alpha * q * ch.wall / (2 * (1 - mat.nu) * mat.k)
        # march to next station
        area_hot = 2 * np.pi * r[i] * ds[i]
        h_b += q * area_hot / eng.mdot_fuel
        p_b -= f * ds[i] / dh * 0.5 * rho * v ** 2
    for k in out:
        out[k] = out[k][::-1]
    out["x"], out["r"], out["t_aw"], out["mach"], out["p_gas"] = c.x, c.r, t_aw[::-1], mach[::-1], p_gas[::-1]
    collapsed = bool(np.isinf(out["T_wg"]).any())
    out["dp_coolant"] = np.inf if collapsed else p_in - p_b
    out["T_out"] = np.nan if collapsed else PropsSI("T", "H", h_b, "P", p_b, coolant)
    out["Q_total"] = np.nan if collapsed else (h_b - PropsSI("H", "T", t_in, "P", p_in, coolant)) * eng.mdot_fuel
    out["p_in"], out["p_out"] = p_in, p_b
    out["channels"], out["material"] = ch, mat
    return out


def check(res, eng, injector_dp_frac=0.2, dp_budget_frac=0.25):
    """Pass/fail summary of a cooling design."""
    ch, mat = res["channels"], res["material"]
    i = int(np.argmax(res["T_wg"]))
    pc = eng.spec.pc
    return {
        "max_wall_T_K": float(res["T_wg"].max()), "at_x_mm": float(res["x"][i] * 1e3),
        "wall_T_ok": bool(res["T_wg"].max() <= mat.t_max),
        "max_heat_flux_MW_m2": float(res["q"].max() / 1e6),
        "coolant_dp_bar": float(res["dp_coolant"] / 1e5),
        "dp_ok": bool(res["dp_coolant"] <= dp_budget_frac * pc),
        "pump_outlet_needed_bar": float((pc * (1 + injector_dp_frac) + res["dp_coolant"]) / 1e5),
        "coolant_out_K": float(res["T_out"]),
        "min_channel_width_mm": float(res["w"].min() * 1e3),
        "width_ok": bool(res["w"].min() >= ch.min_width * 0.999),
        "max_pressure_stress_MPa": float(res["sig_p"].max() / 1e6),
        "pressure_stress_ok": bool(res["sig_p"].max() <= mat.yield_hot / 1.4),
        "max_thermal_stress_MPa": float(res["sig_th"].max() / 1e6),
        "heat_load_MW": float(res["Q_total"] / 1e6),
    }


def passes(chk):
    return all(chk[k] for k in ("wall_T_ok", "dp_ok", "width_ok", "pressure_stress_ok"))
