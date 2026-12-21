import numpy as np
import pytest
from dataclasses import replace

from rocket.cooling import Channels, analyse
from rocket.engine import G0, EngineSpec, design
from rocket.thermo import Combustion


@pytest.fixture(scope="module")
def eng():
    return design()


@pytest.fixture(scope="module")
def cool(eng):
    return analyse(eng, Channels(n=150, height=3e-3))


def test_cstar_matches_ideal_gas_formula():
    c = Combustion("CH4", 3.4, 7e6)
    g, R = c.gamma_c, 8314.46 / c.mw_c
    ideal = np.sqrt(R * c.T_c / g) / (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
    assert c.cstar == pytest.approx(ideal, rel=0.03)      # shifting equilibrium differs slightly


def test_throat_is_minimum_area():
    c = Combustion("CH4", 3.4, 7e6)
    pt = c.throat().p
    assert c.area_ratio(pt) == pytest.approx(1.0, abs=1e-4)
    assert c.area_ratio(pt * 1.2) > 1 and c.area_ratio(pt * 0.8) > 1


def test_hydrogen_beats_methane_and_methane_peaks_near_known_ratio():
    isp = {of: Combustion("CH4", of, 7e6).performance(40, 0)["isp_vac"] for of in (2.6, 3.0, 3.4, 3.8, 4.2)}
    best = max(isp, key=isp.get)
    assert 2.8 <= best <= 3.8
    assert Combustion("H2", 6.0, 7e6).performance(40, 0)["isp_vac"] > max(isp.values()) + 60


def test_thrust_equals_mass_flow_times_isp(eng):
    assert eng.mdot * eng.isp_sl * G0 == pytest.approx(eng.spec.thrust, rel=1e-6)


def test_contour_geometry(eng):
    c = eng.contour
    assert c.r.min() == pytest.approx(eng.rt, rel=1e-6) and c.x[np.argmin(c.r)] == pytest.approx(0, abs=1e-9)
    assert c.r[-1] == pytest.approx(eng.rt * np.sqrt(eng.eps), rel=1e-3)
    m = c.x <= 0
    vol = np.trapezoid(np.pi * c.r[m] ** 2, c.x[m])
    assert vol == pytest.approx(eng.spec.l_star * np.pi * eng.rt ** 2, rel=0.03)


def test_coolant_energy_balance(eng, cool):
    x, r, q = cool["x"], cool["r"], cool["q"]
    ds = np.hypot(np.diff(x), np.diff(r))
    absorbed = np.sum(q[:-1] * 2 * np.pi * r[:-1] * ds)
    assert cool["Q_total"] == pytest.approx(absorbed, rel=0.02)


def test_heat_flux_peaks_at_throat(eng, cool):
    x_peak = cool["x"][np.argmax(cool["q"])]
    assert abs(x_peak) < 0.05 * (cool["x"][-1] - cool["x"][0])


def test_deeper_channels_trade_wall_temperature_for_pressure_drop(eng):
    shallow = analyse(eng, Channels(n=150, height=3e-3))
    deep = analyse(eng, Channels(n=150, height=5e-3))
    assert deep["dp_coolant"] < shallow["dp_coolant"]
    assert deep["T_wg"].max() > shallow["T_wg"].max()


def test_higher_chamber_pressure_raises_heat_flux():
    lo = analyse(design(replace(EngineSpec(), pc=50e5)), Channels(n=150, height=3e-3))
    hi = analyse(design(replace(EngineSpec(), pc=150e5)), Channels(n=150, height=3e-3))
    assert hi["q"].max() > 1.5 * lo["q"].max()


def test_cad_volume_matches_contour(eng, tmp_path):
    pytest.importorskip("cadquery")
    from rocket.cad import export
    ch = Channels(n=150, height=3e-3)
    vol = export(eng, ch, str(tmp_path / "tc"))
    c = eng.contour
    t = ch.wall + ch.height + 2e-3
    analytic = np.trapezoid(np.pi * ((c.r + t) ** 2 - c.r ** 2), c.x) * 1e9
    assert vol == pytest.approx(analytic, rel=0.02)
    assert (tmp_path / "tc.step").exists()
