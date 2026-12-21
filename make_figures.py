"""README figure: the baseline engine and its cooling, plus the trade studies."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rocket.cad import export
from rocket.cooling import analyse, check
from rocket.engine import design
from rocket.optimise import optimise_channels

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

e = design()
table, (ch, chk, res) = optimise_channels(e)
table.round(2).to_csv("results/channel_trade.csv", index=False)
pd.Series({**e.summary(), **{f"channels_{k}": v for k, v in vars(ch).items()}, **chk}).to_csv("results/baseline_design.csv")
vol = export(e, ch, "cad/thrust_chamber")
x = res["x"] * 1e3

fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
a = ax[0, 0]
t = (ch.wall + ch.height + 2e-3) * 1e3
for s in (1, -1):
    a.fill_between(x, s * res["r"] * 1e3, s * (res["r"] * 1e3 + t), color=ORANGE, alpha=0.8, lw=0)
a.plot(x, res["r"] * 1e3, color=INK, lw=1); a.plot(x, -res["r"] * 1e3, color=INK, lw=1)
a.set_aspect("equal"); a.set_xlabel("Axial position from throat (mm)"); a.set_ylabel("Radius (mm)")
a.set_title(f"(a) 100 kN LOX/methane chamber, 70 bar, ε = {e.eps:.1f}", loc="left", color=INK)
a.text(x[0] + 10, 5, f"Throat Ø {2e3 * e.rt:.0f} mm\nExit Ø {2e3 * e.rt * np.sqrt(e.eps):.0f} mm", fontsize=8.5, color=INK)

a = ax[0, 1]
a.plot(x, res["q"] / 1e6, color=BLUE, lw=2)
a.set_xlabel("Axial position (mm)"); a.set_ylabel("Heat flux into wall (MW/m²)")
a.set_title(f"(b) Heat flux peaks at the throat: {res['q'].max() / 1e6:.0f} MW/m²", loc="left", color=INK)

a = ax[0, 2]
a.plot(x, res["T_wg"], color=ORANGE, lw=2, label="Hot-wall temperature")
a.plot(x, res["T_b"], color=BLUE, lw=2, label="Methane coolant")
a.axhline(res["material"].t_max, color=INK2, ls="--", lw=1)
a.text(x[-1], res["material"].t_max + 15, "CuCrZr limit 800 K", color=INK2, fontsize=8.5, ha="right")
i = np.argmax(res["T_wg"])
a.annotate(f"hottest: {res['T_wg'][i]:.0f} K", (x[i], res["T_wg"][i]), (x[i] + 60, res["T_wg"][i] - 120),
           arrowprops=dict(arrowstyle="-", color=INK2), fontsize=8.5, color=INK)
a.set_ylim(0, 950); a.set_xlabel("Axial position (mm)  (coolant flows right → left)"); a.set_ylabel("Temperature (K)")
a.set_title(f"(c) {ch.n} channels × {ch.height * 1e3:.0f} mm: wall stays below limit", loc="left", color=INK)
a.legend(frameon=False, loc="center right")

mr = pd.read_csv("results/mixture_ratio_sweep.csv")
a = ax[1, 0]
a.plot(mr.OF, mr.Isp_sl_ideal_s, color=BLUE, lw=2, marker="o", ms=4)
k = mr.Isp_sl_ideal_s.idxmax()
a.annotate(f"peak Isp at O/F {mr.OF[k]:.1f}", (mr.OF[k], mr.Isp_sl_ideal_s[k]), (mr.OF[k] + 0.25, mr.Isp_sl_ideal_s[k] - 1.5),
           arrowprops=dict(arrowstyle="-", color=INK2), fontsize=8.5)
a.set_xlabel("Oxidiser-to-fuel mass ratio"); a.set_ylabel("Ideal sea-level Isp (s)")
a.set_title("(d) Mixture ratio (70 bar, ε 12.4)", loc="left", color=INK)

pc = pd.read_csv("results/chamber_pressure_sweep.csv")
a = ax[1, 1]
a.plot(pc.pc_bar, pc.Isp_sl_s, color=BLUE, lw=2, marker="o", ms=4)
a.set_xlabel("Chamber pressure (bar)"); a.set_ylabel("Sea-level Isp (s)")
a.set_title("(e) Higher pressure → more efficient engine", loc="left", color=INK)

a = ax[1, 2]
a.plot(pc.pc_bar, pc.coolest_design_wall_K, color=ORANGE, lw=2, marker="o", ms=4)
a.axhline(800, color=INK2, ls="--", lw=1); a.text(pc.pc_bar.max(), 806, "CuCrZr limit 800 K", ha="right", color=INK2, fontsize=8.5)
a.axhline(770, color=INK2, ls=":", lw=1); a.text(pc.pc_bar.max(), 752, "with 30 K design margin", ha="right", color=INK2, fontsize=8.5)
a.set_xlabel("Chamber pressure (bar)"); a.set_ylabel("Coolest hot-wall temperature found (K)")
a.set_title("(f) …but the wall gets much harder to cool", loc="left", color=INK)

fig.tight_layout()
fig.savefig("figures/engine_overview.png", dpi=140)
print("CAD volume mm3", round(vol))
