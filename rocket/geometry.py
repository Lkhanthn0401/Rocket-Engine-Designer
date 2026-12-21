"""
Thrust-chamber contour: cylindrical chamber, converging section, circular
throat arcs, and a Rao 80% thrust-optimised parabolic bell (Rao 1958;
Huzel & Huang 1992, ch. 4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Approximate Rao 80%-bell initial (theta_n) and exit (theta_e) wall angles vs
# area ratio, read from the standard design charts. Good to about +/-1 degree.
_RAO_EPS = np.array([4, 10, 20, 30, 40, 50, 100])
_RAO_TN = np.array([21.5, 26.0, 28.5, 30.0, 31.0, 32.0, 34.5])
_RAO_TE = np.array([14.0, 11.0, 9.0, 8.0, 7.5, 7.0, 6.5])


def rao_angles(eps):
    le = np.log(eps)
    return (np.radians(np.interp(le, np.log(_RAO_EPS), _RAO_TN)),
            np.radians(np.interp(le, np.log(_RAO_EPS), _RAO_TE)))


@dataclass
class Contour:
    x: np.ndarray        # axial position, m (throat at 0)
    r: np.ndarray        # wall radius, m
    rt: float
    rc: float
    eps: float
    l_chamber: float
    l_nozzle: float

    @property
    def area_ratio(self):
        return (self.r / self.rt) ** 2

    def curvature_radius_throat(self):
        return 0.5 * (1.5 + 0.382) * self.rt      # mean of upstream and downstream arcs (Bartz)


def build_contour(rt, eps, contraction=4.0, l_star=1.0, conv_angle_deg=30.0, bell_frac=0.8, n=400):
    """Return the inner wall contour. l_star = chamber volume / throat area (m)."""
    at = np.pi * rt ** 2
    rc = rt * np.sqrt(contraction)
    re = rt * np.sqrt(eps)
    th_c = np.radians(conv_angle_deg)
    r1 = 1.5 * rt                     # upstream throat arc
    r2 = 0.382 * rt                   # downstream throat arc
    rcc = 1.0 * rt                    # chamber-to-cone blend arc

    # converging section, built backwards from the throat
    # throat arc (upstream): angle 0 -> th_c
    a = np.linspace(0, th_c, 40)
    x_a1, r_a1 = -r1 * np.sin(a), rt + r1 * (1 - np.cos(a))
    # blend arc at chamber end
    y_blend_end = rc - rcc * (1 - np.cos(th_c))           # radius where cone meets blend arc
    x_cone = (y_blend_end - r_a1[-1]) / np.tan(th_c)      # axial length of straight cone
    x_cone_end = x_a1[-1] - x_cone
    b = np.linspace(th_c, 0, 30)
    x_b = x_cone_end - rcc * (np.sin(th_c) - np.sin(b))
    r_b = rc - rcc * (1 - np.cos(b))
    x_conv_start = x_b[-1]

    # chamber length from L*: V_c = L* At = V_cyl + V_conv
    xs = np.concatenate([x_b, np.linspace(x_cone_end, x_a1[-1], 20)[1:-1], x_a1[::-1]])
    rs = np.concatenate([r_b, np.linspace(r_b[0], r_a1[-1], 20)[1:-1], r_a1[::-1]])
    o = np.argsort(xs)
    v_conv = np.trapezoid(np.pi * rs[o] ** 2, xs[o])
    v_cyl = max(l_star * at - v_conv, 0.0)
    l_cyl = v_cyl / (np.pi * rc ** 2)

    # divergent: downstream arc then parabola (Rao)
    tn, te = rao_angles(eps)
    c = np.linspace(0, tn, 30)
    x_d, r_d = r2 * np.sin(c), rt + r2 * (1 - np.cos(c))
    l_cone15 = (re - rt) / np.tan(np.radians(15))
    l_bell = bell_frac * (np.sqrt(eps) - 1) * rt / np.tan(np.radians(15)) + 0 * l_cone15
    xn, rn = x_d[-1], r_d[-1]
    xe = l_bell
    # quadratic Bezier between N (slope tn) and E (slope te)
    m1, m2 = np.tan(tn), np.tan(te)
    qx = (re - m2 * xe - rn + m1 * xn) / (m1 - m2)
    qr = rn + m1 * (qx - xn)
    tt = np.linspace(0, 1, 120)
    x_p = (1 - tt) ** 2 * xn + 2 * (1 - tt) * tt * qx + tt ** 2 * xe
    r_p = (1 - tt) ** 2 * rn + 2 * (1 - tt) * tt * qr + tt ** 2 * re

    x_cyl = np.linspace(x_conv_start - l_cyl, x_conv_start, 25)
    x = np.concatenate([x_cyl[:-1], xs[o], x_d[1:], x_p[1:]])
    r = np.concatenate([np.full(len(x_cyl) - 1, rc), rs[o], r_d[1:], r_p[1:]])
    # resample to n points, uniform in x
    xu = np.linspace(x[0], x[-1], n)
    # ensure an exact throat sample
    xu = np.sort(np.append(xu[np.abs(xu) > 1e-9], 0.0))
    ru = np.interp(xu, x, r)
    return Contour(xu, ru, rt, rc, eps, l_cyl + (0 - x_conv_start), xe)
