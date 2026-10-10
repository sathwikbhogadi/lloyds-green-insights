# Carbon methodology + sensitivity — P3 (final numbers)

Date: 2026-10-10 · Engine: `engine/carbon.py` · Data: full 20k (seed 42) ·
Factors: DESNZ 2026 full set (verified against the published workbook)

## 1. What we compute

GHG Protocol **project-level avoided emissions**: baseline scenario vs project
scenario after the green product, per customer, per year. Not Scope 1/2/3
accounting, not PCAF. Every number is an estimate (`is_estimate=True`), every
number carries its formula, inputs, factor refs and assumptions.

Metrics are reported **separately** and never summed across types:
emissions (kg CO2e/yr), energy (kWh/yr), paper (sheets/yr), digital adoption
(accounts switched). Digital adoption is a service metric, not carbon.

RULED_OUT products get `NOT_APPLICABLE` impact skeletons (values None) — no
dashboard total or LLM sentence can include impact for an unavailable product.

## 2. Factors (DESNZ 2026, all verified=TRUE in data/reference/emission_factors.csv)

| activity | value | unit | sheet/row |
|---|---|---|---|
| petrol_average_biofuel_blend | 2.075 | kg CO2e/litre | Fuels |
| diesel_average_biofuel_blend | 2.58354 | kg CO2e/litre | Fuels |
| natural_gas | 0.18231 | kg CO2e/kWh (gross CV) | Fuels |
| uk_grid_electricity_generation | **0.13096** | kg CO2e/kWh | UK electricity, "Electricity generated / Electricity: UK / kWh / 2026" |
| uk_grid_electricity_td_losses | 0.01299 | kg CO2e/kWh | T&D row |
| paper_primary_production | 1343.59114 | kg CO2e/tonne | Paper |

Grid factor double-checked against the workbook: the big drop from the 2025
figure (0.207) is real — DESNZ's own note says the electricity factor is
"prone to fluctuate from year to year as the fuel mix ... changes". The sheet
states its factors "do not include the emissions associated with the
transmission and distribution", and advises organisations to account for T&D
separately — which we do (grid + T&D = 0.14395) wherever electricity is
displaced (GP01 project, GP02 electricity saving, GP03 generation).

## 3. Formulas (actual values substituted)

- **GP01 EV finance** (ICE owner, mileage known):
  `(miles × litres_per_mile × fuel_factor) − (miles × ev_kwh_per_mile × charging_loss × (grid + T&D))`
  e.g. 10,000 mi petrol: (10000 × 0.101 × 2.075) − (10000 × 0.30 × 1.10 × 0.14395)
  = 2095.75 − 475.035 = **1620.715 kg/yr**. Energy trade-off reported
  separately: +3300 kWh charging demand.
  Hybrids: petrol factor, hybrid litres/mile. PHEVs not modelled (stated).
- **GP02 Green home**: `(gas × 0.15 × 0.18231) + (elec × 0.05 × 0.14395)`.
  e.g. 12000 gas / 3000 elec: 328.158 + 21.5925 = **349.7505 kg/yr**,
  1950 kWh saved. Requires ≥6 months of energy data.
- **GP03 Solar**: `kWp × regional_yield × (grid + T&D)`. London 4 kWp × 930
  = 3720 kWh × 0.14395 = **535.494 kg/yr**. Energy metric = min(generation ×
  self-consumption, home usage) — exported surplus not counted (conservative).
- **GP04 Paperless**: `statements/yr × 3 sheets × 4.99 g ÷ 1e6 × 1343.59114`.
  24 statements: 72 sheets, **0.4827 kg/yr**. Printing/postage excluded (no
  factors in scope). `paper_statements_12m` is already annualised by the
  features contract — not scaled twice.

## 4. Population totals (full 20k run, gate-passing + computable)

**These sums are MAXIMUM POTENTIAL — what would be avoided if every eligible
customer switched.** They are not a forecast. The dashboard headline should be
expected impact = propensity × impact, exported per row as
`expected_kg_co2e_weighted` in results.db (and per product as the
`expected_kg` column of the recommender summary).

| product | population | max potential kg CO2e/yr |
|---|---|---|
| GP01 | 12,685 | 17,587,142 |
| GP02 | 10,576 | 3,829,513 |
| GP03 | 11,413 | 5,876,143 |
| GP04 | 8,066 | 3,066 |

Ruled-out customers carry NO impact (NOT_APPLICABLE) by design.

Recommendation thresholds (from models.thresholds, val split, max F1 capped at
top 20%): GP01 0.137 · GP02 0.147 · GP03 0.171 · GP04 0.415.
CONFIDENCE_MIN = 0.6: below it a product is INSUFFICIENT_DATA, never an
auto-offer (see confidence_distribution.md — at most ~2% of customers fall
below 0.6; median confidence is 0.91–0.94).

## 5. Sensitivity (±20% each input, in isolation; full table in sensitivity.csv)

All responses are linear (the formulas are multiplicative) — a useful sanity
check. Largest movers per product:

| input | product | %Δ total per ±20% input |
|---|---|---|
| solar system size / all regional yields | GP03 | ±20% |
| paper grams/sheet, sheets/statement, paper factor | GP04 | ±20% |
| natural gas factor, gas saving share | GP02 | ±18% |
| petrol factor | GP01 | ±16% |
| petrol litres/mile | GP01 | ±14% |
| grid generation factor | GP03 | ∓18% (sign flips: dirtier grid = more avoided) |
| grid generation factor | GP01 | ∓5.5% (dirtier grid = less avoided — EVs charge from it) |
| T&D losses | all | ≤1.8% |
| solar self-consumption share | GP03 | 0% on emissions (only the energy metric) |

Interpretation: GP01 is most exposed to the driving-efficiency assumption
(litres/mile), GP02 to the fabric-saving share, GP03 to system size/yield.
The DESNZ grid factor uncertainty moves GP01 and GP03 in opposite directions —
worth one sentence in the final slides.

## 5b. Uncertainty band on every estimate

Each OK emissions estimate carries `inputs.uncertainty_range` (low / high / +/- %) and a matching sentence in
`assumptions`. The band combines the one-at-a-time +/-20% swings from `sensitivity.csv` as a
root-sum-of-squares: **GP01 +/-27%, GP02 +/-26%, GP03 +/-34%, GP04 +/-35%**. GP01 is conservative (both
petrol and diesel factors are counted although each customer uses one). The point estimate is unchanged; the
API's business summary also reports the band on the expected portfolio total.

## 6. Limitations (stated on every estimate)

- PHEVs not modelled; hybrids treated as petrol (documented).
- Solar yields are regional PVGIS approximations, not per-roof.
- Exported solar surplus earns no energy credit.
- Paper excludes printing and postage.
- Rebound effect after efficiency upgrades ignored.
- All 6 emission factors (DESNZ 2026) and all 23 assumptions (DESNZ 2026, PVGIS 2026, Energy Saving Trust
  2026) are verified=TRUE; the assumptions are still typical values, not measurements for each customer.
- **Operational emissions only:** manufacturing (embodied) emissions of EVs, batteries, solar panels and
  insulation materials are excluded, so lifetime net savings are smaller than the annual figures suggest.
- **Grid-average factor**, not a marginal factor, and a single year: future grid decarbonisation (which
  increases EV savings and reduces solar savings over time) is not modelled.
- **EV assumption:** the EV replaces the current vehicle one-for-one at the same annual mileage.
- **Avoided emissions are project-level estimates** (GHG Protocol project accounting). They are reported
  separately and are not netted against the bank's own inventory or its financed emissions; no share of the
  saving is attributed to the bank's financing (that would need a PCAF-style attribution).
- Carbon is deterministic; propensity (interest) is ML's job and is shown
  separately — high impact ≠ high propensity.

## 7. Reproduce

```
python -m pytest tests/test_engine_carbon.py tests/test_scenarios.py -q
python -m engine.recommender --data data/generated
python -m engine.sensitivity
```
