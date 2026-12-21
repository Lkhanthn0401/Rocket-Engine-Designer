"""3-D thrust-chamber liner for Fusion 360 / FEA: inner contour + hot wall + channel layer + closeout."""
from __future__ import annotations

import numpy as np


def liner_solid(eng, ch, closeout=2.0e-3, n_pts=160):
    import cadquery as cq
    c = eng.contour
    idx = np.unique(np.linspace(0, len(c.x) - 1, n_pts).astype(int))
    x, r = c.x[idx] * 1e3, c.r[idx] * 1e3                      # mm
    t = (ch.wall + ch.height + closeout) * 1e3
    pts = [(float(a), float(b)) for a, b in zip(x, r)] + [(float(a), float(b + t)) for a, b in zip(x[::-1], r[::-1])]
    return cq.Workplane("XY").polyline(pts).close().revolve(360, (0, 0, 0), (1, 0, 0))


def export(eng, ch, stem="cad/thrust_chamber"):
    import cadquery as cq
    solid = liner_solid(eng, ch)
    cq.exporters.export(solid, f"{stem}.step")
    cq.exporters.export(solid, f"{stem}.stl")
    return solid.val().Volume()
