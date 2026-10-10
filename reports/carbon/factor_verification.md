# Emission factor verification — P3 (Phase 0)

**Date checked:** 2026-10-10
**Source used:** UK Government GHG Conversion Factors for Company Reporting — **"Conversion factors 2026: full set"**, Department for Energy Security & Net Zero (DESNZ).
Published 11 June 2026, last updated 31 July 2026 (July update corrected the *flat file* only; the full set was not revised and is what we used).
Landing page: https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026
File: `ghg-conversion-factors-2026-full-set.xlsx` (assets.publishing.service.gov.uk, 2.01 MB)
**All six rows in `data/reference/emission_factors.csv` corrected and set `verified=TRUE`.**

## 1. Emission factors (emission_factors.csv)

| activity | unit | our old value (unverified) | official 2026 value | delta | sheet / row used |
|---|---|---|---|---|---|
| petrol_average_biofuel_blend | litre | 2.0844 | **2.075** | −0.45% | `Fuels` → Liquid fuels → Petrol (average biofuel blend), unit = litres, kg CO2e |
| diesel_average_biofuel_blend | litre | 2.5121 | **2.58354** | +2.8% | `Fuels` → Liquid fuels → Diesel (average biofuel blend), unit = litres, kg CO2e |
| natural_gas | kWh (gross CV) | 0.1829 | **0.18231** | −0.3% | `Fuels` → Gaseous fuels → Natural gas, unit = kWh (Gross CV), kg CO2e |
| uk_grid_electricity_generation | kWh | 0.2071 | **0.13096** | **−36.8%** | `UK electricity` → Electricity generated / Electricity: UK, year 2026, kg CO2e |
| uk_grid_electricity_td_losses | kWh | 0.0183 | **0.01299** | −29.0% | `Transmission and distribution` → T&D- UK electricity, year 2026, kg CO2e |
| paper_primary_production | tonne | 919.4 | **1343.59114** | **+46.1%** | `Material use` → Paper / Paper and board: paper, column "Primary material production", kg CO2e |

Notes:
- Fuel factors are **combustion-only** (direct); WTT factors live on separate `WTT-*` sheets and are excluded, matching our `scope_note`.
- The 2026 electricity factor dropped sharply vs earlier years (the workbook's own "UK electricity" sheet states a significant decrease in the 2026 publication, driven by grid decarbonisation). Our old 0.2071 was from memory of an older vintage — now corrected.
- "Electricity consumption" = generation + T&D = 0.13096 + 0.01299 = **0.14395 kg CO2e/kWh** — this is the combined grid factor used by GP01/GP02/GP03 (decision A3: T&D included).
- Paper: we use the *Primary material production* column for *Paper and board: paper*, consistent with `scope_note` (closed-loop not assumed).
- Hand-calculated unit tests use **injected** factors (brief §5), so this correction does not change any expected test value.

## 2. Solar yields (carbon_assumptions.csv)

Status: **kept as documented team assumptions** (PVGIS approximations, `verified=FALSE` intentionally).
Action: spot-check 3 representative cities against PVGIS (London / Edinburgh / Cardiff) in the 07:00–08:00 block on 2026-10-11; if within ±5%, the 12-region table stands as documented approximations.

## 3. Other assumptions (carbon_assumptions.csv)

All remain **documented team assumptions** with rationale in the CSV (`source_or_rationale` column); they are not DESNZ-published values and are marked `verified=FALSE` on purpose:

| assumption | value | rationale (already in CSV) |
|---|---|---|
| petrol/diesel/hybrid litres per mile | 0.101 / 0.086 / 0.065 | ~45 / ~53 / ~70 UK mpg |
| ev_kwh_per_mile | 0.30 | ~3.3 miles/kWh, mid-size BEV |
| ev_charging_loss_factor | 1.10 | 10% charging losses |
| solar_system_size_kwp | 4.0 | typical UK domestic system |
| solar_self_consumption_share | 0.50 | share of generation used in-home |
| green_home gas/elec saving shares | 0.15 / 0.05 | fabric-efficiency package; cite Energy Saving Trust if available |
| paper_sheets_per_statement | 3 | pages per mailed statement incl. letter |
| paper_grams_per_sheet | 4.99 | 80 gsm A4 — already `verified=TRUE`, arithmetic |

**Hybrid fuel factor:** no separate DESNZ "hybrid" row exists — a regular hybrid burns petrol, so GP01 uses the **petrol factor** for hybrid. The consumption difference is captured by `hybrid_litres_per_mile`. Known limitation: **plug-in hybrids (PHEVs), which also charge from the grid, are not modelled.**

## 4. Impact on engine outputs

- Values change for real runs (example: GP03 London with official factors and T&D: 4.0 × 930 × 0.14395 = **535.50 kg CO2e/yr**).
- Unit tests are unaffected (injected factors).
- Methodology doc must cite the **2026 DESNZ release** with the exact sheets above.
