# Regen-Cooled Rocket Engine Designer

A design tool for liquid rocket thrust chambers. You give it the thrust, chamber pressure and propellants and it:

1. Computes the **combustion chemistry** (flame temperature, gas properties, c*, Isp) the same way NASA's CEA program does
2. Sizes the **chamber and bell nozzle**
3. Designs the **regenerative cooling channels** that keep the copper wall from melting, using real methane properties
4. Checks the **wall stresses**
5. Exports the chamber as a **STEP/STL CAD model** for Fusion 360 or FEA.

![Engine overview](figures/engine_overview.png)

## Understand it in 5 minutes

**The problem.** Burning liquid oxygen and methane produces gas at about **3,550 K**, far hotter than copper's melting point (1,358 K). At the throat, the heat flowing into the wall is about **64 MW/m²**, roughly what the surface of the Sun radiates. Without cooling, the chamber would melt within seconds.

**The solution: regenerative cooling.** Before the fuel is burned, it's pumped through about 180 narrow channels cut into the copper liner. The cold methane (120 K) soaks up the heat and keeps the wall below about 800 K, and that heat isn't wasted because it goes back into the propellant. That's where "regenerative" comes from.

**How the tool works, step by step:**

| Step | Method | What it gives |
|---|---|---|
| Combustion | Chemical equilibrium (Cantera), then expansion with shifting equilibrium, as in NASA CEA (Gordon & McBride 1994) | flame temperature, c*, Isp, gas properties |
| Sizing | Thrust = C_F × p_c × A_t; chamber length from L* = 1.0 m | throat and exit size, mass flow |
| Nozzle shape | Rao 80% thrust-optimised bell (parabolic approximation) | wall contour |
| Gas-side heat | Bartz correlation with property correction | heat-transfer coefficient along the wall |
| Wall | 1-D conduction; ribs treated as cooling fins | hot-wall and cold-wall temperatures |
| Coolant | Gnielinski correlation, real methane properties (CoolProp), marched from nozzle exit to injector | coolant temperature and pressure drop |
| Structure | Ligament bending from coolant pressure; thermal stress through the wall | stress margins |
| Design | Grid search over channel count and depth: lowest pressure drop that keeps every limit | the channel design |

The channels **split in two (bifurcate)** in the wide part of the nozzle wherever the wall between ribs would otherwise be over-stressed. Real engines do the same.

## Baseline design: 100 kN LOX/methane, 70 bar

| | |
|---|---|
| Flame temperature | 3,555 K |
| c* (98% combustion efficiency) | 1,804 m/s |
| Specific impulse | **300 s** sea level, **333 s** vacuum |
| Mass flow | 34.0 kg/s (O/F 3.4) |
| Throat / exit / chamber diameter | 106 / 373 / 211 mm (area ratio 12.4) |
| Length | 703 mm |
| Peak heat flux (throat) | 64 MW/m² |
| Total heat into coolant | 9.3 MW |
| Cooling channels | 180 × 4 mm deep, 1 mm ribs, 0.8 mm hot wall (CuCrZr) |
| Hottest wall | **764 K** (limit 800 K) |
| Coolant pressure drop | 13 bar, so the fuel pump must deliver about 97 bar |
| Methane outlet temperature | 448 K |

**Finding 1: the hottest point is not the throat.** The throat has the highest heat flux, but the coolant there is still cold and fast-moving. The wall runs hottest at the injector end, where the methane arrives already warmed to about 450 K.

**Finding 2: the best mixture ratio is O/F ≈ 3.2**, slightly fuel-rich of the stoichiometric ratio (4.0). Lighter exhaust molecules give a faster exhaust, which outweighs the small loss in flame temperature.

**Finding 3: chamber pressure is limited by cooling, not by performance.** At constant 100 kN thrust:

| Chamber pressure | Sea-level Isp | Throat Ø | Coolest wall achievable | Coolable? |
|---|---|---|---|---|
| 50 bar | 289 s | 127 mm | 658 K | yes |
| 70 bar | 300 s | 106 mm | 691 K | yes |
| 100 bar | 310 s | 87 mm | 771 K | marginal (needs < 770 K) |
| 150 bar | 321 s | 70 mm | 864 K | no |
| 200 bar | 328 s | 60 mm | 945 K | no |

Higher pressure raises the heat flux (roughly with p_c^0.8) **and** shrinks the throat, which leaves less room for channels. At 150 bar I also tried a thinner wall (0.6 mm), the NASA GRCop-42 alloy (allowed to about 950 K), both together, and doubling the allowed pump pressure. **None of these was enough on its own** in this channel design space. The designs either ran too hot, needed channels narrower than 0.8 mm, or needed too much pressure drop. This explains why high-pressure engines combine advanced alloys, very high pump pressures and **film cooling** (a fuel layer injected along the wall), which this tool does not model.

**Note on fatigue:** the thermal stress through the hot wall (about 230 MPa) is above the copper's hot yield strength, so the wall yields a little on every firing. That's normal for regeneratively cooled chambers and is why their life is limited by low-cycle fatigue, measured in firings rather than hours.

## Tests

```
python -m pytest -v      →  10 passed
```

| Test | Check |
|---|---|
| c* vs ideal-gas formula | equilibrium chemistry agrees with the closed-form result within 3% |
| Throat | the throat is exactly the minimum-area point of the flow |
| Propellants | LOX/H2 beats LOX/CH4 by > 60 s; methane's best O/F is between 2.8 and 3.8 |
| Thrust | mass flow × Isp × g₀ = thrust |
| Geometry | throat and exit radii are correct; chamber volume = L* × throat area |
| Energy balance | heat into the coolant = heat flux integrated over the wall (within 2%) |
| Heat flux | peaks at the throat |
| Trade-off | deeper channels mean a lower pressure drop but a hotter wall |
| Pressure | 150 bar gives more than 1.5× the heat flux of 50 bar |
| CAD | the STEP model's volume matches the contour integral within 2% |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -v
python make_figures.py          # baseline design, channel trade, CAD export (about 1 min)
python -m rocket.studies        # mixture-ratio and chamber-pressure trade studies (about 8 min)
```

Change the design in Python:

```python
from rocket.engine import EngineSpec, design
from rocket.optimise import optimise_channels
e = design(EngineSpec(thrust=50e3, pc=60e5, of=3.3))
table, (channels, check, profile) = optimise_channels(e)
print(e.summary(), channels, check)
```

## CAD

`cad/thrust_chamber.step` and `.stl` contain the liner (hot wall + channel layer + 2 mm closeout) as a solid of revolution. Open it in Fusion 360 to add the channels, flanges and injector, or use it for a thermal/structural FEA with the heat-flux profile from `results/`.

## Project structure

```
├── make_figures.py
├── rocket/
│   ├── thermo.py        equilibrium combustion + shifting expansion (Cantera), c*, Isp
│   ├── geometry.py      chamber + Rao bell contour
│   ├── engine.py        sizing from thrust and chamber pressure
│   ├── cooling.py       Bartz / fin / Gnielinski cooling march, stresses, checks
│   ├── optimise.py      channel design search
│   ├── studies.py       mixture-ratio, chamber-pressure and high-pressure-fix studies
│   └── cad.py           CadQuery STEP/STL export
├── results/             CSV results     cad/  STEP + STL     figures/
└── tests/
```

## Limitations

- **Not validated against a real engine or test data.** The chemistry matches CEA-style results, but the heat transfer uses textbook correlations. Bartz is known to over-predict throat heat flux, often by 20–50%, so the design is conservative.
- GRI-Mech thermodynamic data are fitted up to about 3,000–3,500 K, so the 3,555 K chamber is a small extrapolation.
- 1-D heat transfer, no film cooling, no soot or carbon-deposit layer, and no channel curvature effects.
- The Rao bell angles are approximate chart values (±1°), and the material properties are typical values, not certified data.
- The structural check is a simple strip-bending estimate, not an FEA.

## Design decisions

- **Fuel as the coolant.** The methane is already flowing and cold, and the heat it absorbs goes back into the engine, so no energy is thrown away.
- **Throat as the critical design point.** The gas reaches the speed of sound there, so the heat-transfer coefficient peaks; Bartz scales it with (A_t/A)^0.9. Channel sizing is driven by this region.
- **Thin hot wall (0.8 mm).** A thicker wall is stronger but raises the temperature drop through it, making the hot side hotter. The design balances cooling against pressure stress, with channels bifurcating where ribs would be over-stressed.
- **Methane as the fuel.** Denser than hydrogen (smaller tanks), cleaner-burning than kerosene (less coking in the channels), and producible on Mars, with Isp between the two.

## Author

Lakshmi Khanthn, Mechanical Engineering, Universiti Teknologi PETRONAS

## License

MIT
