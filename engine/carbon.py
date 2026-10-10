"""
engine.carbon — deterministic impact functions (FR4).

Methodology: GHG Protocol project-level avoided emissions (baseline vs project
scenario after the green product). NOT Scope 1/2/3 accounting, NOT PCAF.

Rules (brief section 5):
- Pure functions: Facts in, list[ImpactEstimate] out. No I/O, no randomness.
- Factors object is injected (never read CSVs here) so tests pin exact values.
- Missing input -> status INSUFFICIENT_DATA, value None, assumptions say what
  is missing. Never guess, never substitute an average.
- Metrics reported SEPARATELY: emissions_kg_co2e / energy_kwh / paper_sheets /
  digital_adoption. Digital adoption is NOT a carbon reduction; paper and
  digital are never summed into a "total impact".
- Full precision stored; rounding is the LLM/dashboard's job.

Facts keys (the agreed 42-column features contract, relevant subset):
  fuel_type            'none'|'petrol'|'diesel'|'hybrid'|'electric'
  has_vehicle          0/1
  annual_mileage       float, may be NaN
  flag_conflict_ev_fuel 0/1   (EV recorded AND >= GBP50 fuel spend)
  elec_kwh_12m         float, annualised by features contract; NaN if no data
  gas_kwh_12m          float, annualised; 0 valid for electric-heated homes
  energy_months_observed int 0-12
  region               str e.g. 'London'; NaN if unknown
  paper_statements_12m float, ALREADY ANNUALISED by features contract (spec)
  paper_statements_last_month float; 0 = already paperless

Run: python -m engine.carbon       (worked example with the real CSV factors)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.schema import ImpactEstimate  # noqa: E402
from engine.factors import Factors  # noqa: E402

METHODOLOGY = ("GHG Protocol project-level avoided-emissions approach "
               "(baseline vs project scenario)")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _num(v: Any) -> Optional[float]:
    """float or None (None/NaN/''/'nan' -> None)."""
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip()
        if v == "" or v.lower() == "nan":
            return None
        try:
            v = float(v)
        except ValueError:
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _flag(v: Any) -> int:
    return 1 if _num(v) is not None and float(v) == 1 or v is True else 0


def _txt(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    s = str(v).strip()
    return s if s and s.lower() != "nan" else None


def _est(metric: str, value: Optional[float], unit: str, status: str,
         formula: str, inputs: dict[str, Any], factors_list: list,
         assumptions: list[str]) -> ImpactEstimate:
    return ImpactEstimate(
        metric=metric, value=value, unit=unit, horizon="per year",
        status=status, formula=formula, inputs=inputs,
        factors=factors_list, assumptions=assumptions,
        methodology=METHODOLOGY, is_estimate=True,
    )


def _g(x: float) -> str:
    """Compact number for formula strings (10000, 0.101, 2.075)."""
    return f"{x:g}"


# ----------------------------------------------------------------------
# GP01 — EV Finance
# ----------------------------------------------------------------------
def gp01_ev(facts, f: Factors) -> list[ImpactEstimate]:
    fuel = _txt(facts.get("fuel_type")) or "none"
    has_vehicle = _num(facts.get("has_vehicle")) == 1
    miles = _num(facts.get("annual_mileage"))
    conflict = _num(facts.get("flag_conflict_ev_fuel")) == 1

    em_unit, en_unit = "kg CO2e", "kWh"
    common_f = ["ev_kwh_per_mile", "ev_charging_loss_factor"]
    em_formula = ("annual_mileage × litres_per_mile × fuel_factor "
                  "− annual_mileage × ev_kwh_per_mile × charging_loss × "
                  "(grid_generation + T&D)")
    en_formula = "annual_mileage × ev_kwh_per_mile × charging_loss"
    em_inputs: dict[str, Any] = {"fuel_type": fuel, "annual_mileage": miles}
    en_inputs: dict[str, Any] = dict(em_inputs)

    # ---- NOT_APPLICABLE: no baseline vehicle to replace ----
    if fuel == "none" or not has_vehicle:
        reason = "no vehicle recorded, so there is no petrol/diesel baseline to replace"
        return [
            _est("emissions_kg_co2e", None, em_unit, "NOT_APPLICABLE",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "EV finance replaces an existing ICE vehicle; "
                          "customers without a vehicle are scored by ML with a low propensity, "
                          "not blocked by data."]),
            _est("energy_kwh", None, en_unit, "NOT_APPLICABLE",
                 f"not calculated: {reason}", en_inputs, [], [reason]),
        ]

    # ---- electric recorded ----
    if fuel == "electric":
        if conflict:
            reason = ("records show an electric vehicle but fuel spend is present; "
                      "the annual mileage of the petrol vehicle is unknown")
            return [
                _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                     f"not calculated: {reason}", em_inputs, [],
                     [reason, "Missing input: annual mileage of the second (petrol) vehicle. "
                              "Never estimated."]),
                _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                     f"not calculated: {reason}", en_inputs, [],
                     [reason, "Charging demand of the unrecorded petrol vehicle is unknown."]),
            ]
        reason = "electric vehicle with no petrol/diesel replacement use case"
        return [
            _est("emissions_kg_co2e", None, em_unit, "NOT_APPLICABLE",
                 f"not calculated: {reason}", em_inputs, [], [reason]),
            _est("energy_kwh", None, en_unit, "NOT_APPLICABLE",
                 f"not calculated: {reason}", en_inputs, [], [reason]),
        ]

    # ---- ICE vehicle (petrol / diesel / hybrid) ----
    if fuel not in ("petrol", "diesel", "hybrid"):
        reason = f"unknown fuel_type '{fuel}'"
        return [
            _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [], [reason]),
            _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", en_inputs, [], [reason]),
        ]

    if miles is None:
        reason = "annual mileage unknown (vehicles.annual_mileage is missing)"
        return [
            _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "Missing input: annual_mileage. Never estimated."]),
            _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", en_inputs, [],
                 [reason, "Missing input: annual_mileage. Never estimated."]),
        ]

    lpm = f.val(f"{fuel}_litres_per_mile")
    factor_name = ("diesel_average_biofuel_blend" if fuel == "diesel"
                   else "petrol_average_biofuel_blend")
    ff = f.em(factor_name)
    ev = f.val("ev_kwh_per_mile")
    loss = f.val("ev_charging_loss_factor")
    grid = f.em("uk_grid_electricity_generation")
    td = f.em("uk_grid_electricity_td_losses")

    baseline = miles * lpm * ff
    project = miles * ev * loss * (grid + td)
    avoided = baseline - project
    energy_added = miles * ev * loss

    assump = [
        f"litres_per_mile = {lpm:g} for {fuel} (team assumption, carbon_assumptions.csv).",
        "Hybrid vehicles use the petrol factor: a regular hybrid burns petrol; the "
        "difference is captured by hybrid_litres_per_mile. Plug-in hybrids (PHEVs), "
        "which also charge from the grid, are not modelled.",
        f"EV charging uses ev_kwh_per_mile={ev:g} and charging_loss={loss:g} "
        "(team assumptions).",
        "Grid factor = generation + transmission & distribution losses "
        "(DESNZ 2026; solar/EV electricity displaces delivered grid electricity).",
    ]
    em_formula_full = (f"({_g(miles)} miles × {_g(lpm)} L/mile × {_g(ff)} kg CO2e/L) "
                       f"− ({_g(miles)} miles × {_g(ev)} kWh/mile × {_g(loss)} "
                       f"× ({_g(grid)} + {_g(td)}) kg CO2e/kWh)")
    em_inputs_full = {
        "annual_mileage": miles, "fuel_type": fuel, "litres_per_mile": lpm,
        "fuel_factor": ff, "fuel_factor_name": factor_name,
        "ev_kwh_per_mile": ev, "charging_loss_factor": loss,
        "grid_generation_factor": grid, "grid_td_factor": td,
        "baseline_kg": baseline, "project_kg": project,
    }
    em = _est("emissions_kg_co2e", avoided, em_unit, "OK", em_formula_full,
              em_inputs_full,
              [f.ref(factor_name), f.ref("uk_grid_electricity_generation"),
               f.ref("uk_grid_electricity_td_losses"),
               f.ref("ev_kwh_per_mile"), f.ref("ev_charging_loss_factor"),
               f.ref(f"{fuel}_litres_per_mile")],
              assump)

    en_inputs_full = {
        "annual_mileage": miles, "ev_kwh_per_mile": ev,
        "charging_loss_factor": loss, "charging_kwh": energy_added,
    }
    en = _est("energy_kwh", energy_added, en_unit, "OK",
              f"{_g(miles)} miles × {_g(ev)} kWh/mile × {_g(loss)} charging loss",
              en_inputs_full,
              [f.ref("ev_kwh_per_mile"), f.ref("ev_charging_loss_factor")],
              ["Extra electricity used for EV charging — a trade-off shown "
               "honestly, NOT a saving.",
               "Baseline petrol/diesel energy is not reported here; the emissions "
               "estimate carries the comparison."])
    return [em, en]


# ----------------------------------------------------------------------
# GP02 — Green Home Loan
# ----------------------------------------------------------------------
def gp02_green_home(facts, f: Factors) -> list[ImpactEstimate]:
    months = _num(facts.get("energy_months_observed"))
    elec = _num(facts.get("elec_kwh_12m"))
    gas = _num(facts.get("gas_kwh_12m"))
    months_i = int(months) if months is not None else 0

    em_inputs: dict[str, Any] = {
        "elec_kwh_12m": elec, "gas_kwh_12m": gas,
        "energy_months_observed": months_i,
    }
    em_unit, en_unit = "kg CO2e", "kWh"

    if months_i == 0 or (elec is None and gas is None):
        reason = "no energy usage data recorded (energy_months_observed == 0)"
        return [
            _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "Missing inputs: elec_kwh_12m, gas_kwh_12m. Never estimated."]),
            _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "Missing inputs: elec_kwh_12m, gas_kwh_12m. Never estimated."]),
        ]

    if months_i < 6:
        reason = (f"only {months_i} months of energy data; annualising fewer than "
                  f"6 months is unreliable because of seasonality")
        return [
            _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "Energy bills are strongly seasonal; a short window would "
                          "misstate the annual saving."]),
            _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "Energy bills are strongly seasonal; a short window would "
                          "misstate the annual saving."]),
        ]

    if elec is None or gas is None:
        reason = "energy usage data incomplete"
        return [
            _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [], [reason]),
            _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [], [reason]),
        ]

    gs = f.val("green_home_gas_saving_share")
    es = f.val("green_home_electricity_saving_share")
    gas_f = f.em("natural_gas")
    grid = f.em("uk_grid_electricity_generation")
    td = f.em("uk_grid_electricity_td_losses")

    gas_saved = gas * gs
    elec_saved = elec * es
    avoided = gas_saved * gas_f + elec_saved * (grid + td)
    energy = gas_saved + elec_saved

    em_formula = (f"({_g(gas)} kWh × {_g(gs)} × {_g(gas_f)} kg CO2e/kWh) + "
                  f"({_g(elec)} kWh × {_g(es)} × ({_g(grid)} + {_g(td)}) kg CO2e/kWh)")
    em_inputs_full = {
        "gas_kwh_12m": gas, "elec_kwh_12m": elec,
        "energy_months_observed": months_i,
        "gas_saving_share": gs, "elec_saving_share": es,
        "natural_gas_factor": gas_f, "grid_generation_factor": grid,
        "grid_td_factor": td, "gas_saved_kwh": gas_saved,
        "elec_saved_kwh": elec_saved,
    }
    assump = [
        f"green_home_gas_saving_share = {gs:g} — typical fabric-efficiency package "
        "(team assumption; cite Energy Saving Trust if available).",
        f"green_home_electricity_saving_share = {es:g} — heating controls/efficiency "
        "(team assumption).",
        f"Energy data covers {months_i} of 12 months (>= 6 required).",
    ]
    em = _est("emissions_kg_co2e", avoided, em_unit, "OK", em_formula,
              em_inputs_full,
              [f.ref("natural_gas"), f.ref("uk_grid_electricity_generation"),
               f.ref("uk_grid_electricity_td_losses"),
               f.ref("green_home_gas_saving_share"),
               f.ref("green_home_electricity_saving_share")],
              assump)

    en_formula = f"{_g(gas)} kWh × {_g(gs)} + {_g(elec)} kWh × {_g(es)}"
    en_inputs_full = {
        "gas_kwh_12m": gas, "elec_kwh_12m": elec,
        "gas_saved_kwh": gas_saved, "elec_saved_kwh": elec_saved,
        "energy_saved_kwh": energy,
    }
    en = _est("energy_kwh", energy, en_unit, "OK", en_formula, en_inputs_full,
              [f.ref("green_home_gas_saving_share"),
               f.ref("green_home_electricity_saving_share")],
              ["Energy saved per year (gas + electricity combined as kWh).",
               "Excludes any rebound effect (occupants may heat to a higher "
               "temperature after efficiency upgrades)."])
    return [em, en]


# ----------------------------------------------------------------------
# GP03 — Solar Finance
# ----------------------------------------------------------------------
def gp03_solar(facts, f: Factors) -> list[ImpactEstimate]:
    region = _txt(facts.get("region"))
    elec = _num(facts.get("elec_kwh_12m"))

    em_inputs: dict[str, Any] = {"region": region, "elec_kwh_12m": elec}
    em_unit, en_unit = "kg CO2e", "kWh"

    yield_key = f"solar_yield_{region}" if region else None
    if region is None or yield_key not in f.assumptions:
        reason = (f"no solar yield known for region '{region}'" if region
                  else "region unknown")
        return [
            _est("emissions_kg_co2e", None, em_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [],
                 [reason, "Solar yield depends on region (PVGIS approximations); "
                          "never estimated for an unknown region."]),
            _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                 f"not calculated: {reason}", em_inputs, [], [reason]),
        ]

    kwp = f.val("solar_system_size_kwp")
    yld = f.val(yield_key)
    self_share = f.val("solar_self_consumption_share")
    grid = f.em("uk_grid_electricity_generation")
    td = f.em("uk_grid_electricity_td_losses")

    gen = kwp * yld
    avoided = gen * (grid + td)  # A3: T&D included (consistent with GP01/GP02)

    em_formula = (f"{_g(kwp)} kWp × {_g(yld)} kWh/kWp/year × "
                  f"({_g(grid)} + {_g(td)}) kg CO2e/kWh")
    em_inputs_full = {
        "region": region, "solar_system_size_kwp": kwp, "solar_yield_kwh_per_kwp": yld,
        "generation_kwh": gen, "grid_generation_factor": grid, "grid_td_factor": td,
    }
    assump = [
        f"solar_system_size_kwp = {kwp:g} — typical UK domestic system (team assumption).",
        f"solar_yield for {region} = {yld:g} kWh/kWp/year (PVGIS approximation, "
        "regional not per-roof).",
        "Grid factor = generation + T&D: solar mainly replaces electricity the home "
        "would otherwise buy from the grid (consistency with GP01/GP02).",
        "No credit for exported surplus beyond self-consumption is taken in the "
        "energy metric; emissions are counted on full generation displacing grid.",
    ]
    em = _est("emissions_kg_co2e", avoided, em_unit, "OK", em_formula,
              em_inputs_full,
              [f.ref("uk_grid_electricity_generation"),
               f.ref("uk_grid_electricity_td_losses"),
               f.ref("solar_system_size_kwp"), f.ref(yield_key)],
              assump)

    if elec is None:
        reason = "home electricity usage unknown (no energy data)"
        return [em,
                _est("energy_kwh", None, en_unit, "INSUFFICIENT_DATA",
                     f"not calculated: {reason}", em_inputs, [],
                     [reason, "Grid electricity displaced cannot be capped without "
                              "the home's own usage; never estimated."])]

    energy = min(gen * self_share, elec)
    en_formula = (f"min({_g(gen)} kWh × {_g(self_share)} self-consumption, "
                  f"{_g(elec)} kWh home usage)")
    en_inputs_full = {
        "generation_kwh": gen, "self_consumption_share": self_share,
        "elec_kwh_12m": elec, "grid_energy_displaced_kwh": energy,
    }
    en = _est("energy_kwh", energy, en_unit, "OK", en_formula, en_inputs_full,
              [f.ref("solar_self_consumption_share")],
              ["Grid electricity the home no longer buys: the part of generation "
               "used behind the meter, capped at the home's actual usage.",
               "Exported surplus is not counted as displaced grid energy "
               "(conservative)."])
    return [em, en]


# ----------------------------------------------------------------------
# GP04 — Paperless Banking
# ----------------------------------------------------------------------
def gp04_paperless(facts, f: Factors) -> list[ImpactEstimate]:
    last = _num(facts.get("paper_statements_last_month"))
    stmts = _num(facts.get("paper_statements_12m"))  # ALREADY annualised (spec)

    em_inputs: dict[str, Any] = {
        "paper_statements_last_month": last,
        "paper_statements_12m": stmts,
    }
    paperless = last is not None and last == 0

    def _three(status: str, formula: str, assumptions: list[str],
               inputs: Optional[dict] = None) -> list[ImpactEstimate]:
        inp = inputs if inputs is not None else em_inputs
        return [
            _est("paper_sheets", None, "sheets", status, formula, inp, [],
                 list(assumptions)),
            _est("emissions_kg_co2e", None, "kg CO2e", status, formula, inp, [],
                 list(assumptions)),
            _est("digital_adoption", None, "account switched to digital", status,
                 formula, inp, [], list(assumptions)),
        ]

    if paperless:
        reason = "already paperless (zero paper statements in the last observed month)"
        return _three("NOT_APPLICABLE", f"not calculated: {reason}", [reason])

    if stmts is None:
        reason = "no digital_usage rows; number of paper statements unknown"
        return _three("INSUFFICIENT_DATA", f"not calculated: {reason}",
                      [reason,
                       "Missing input: paper_statements_12m. Never estimated."])

    per_stmt = f.val("paper_sheets_per_statement")
    g_per = f.val("paper_grams_per_sheet")
    paper_f = f.em("paper_primary_production")

    sheets = stmts * per_stmt
    paper_kg = sheets * g_per / 1000.0
    paper_t = paper_kg / 1000.0
    avoided = paper_t * paper_f

    common = [
        "paper_statements_12m is ALREADY annualised in the features contract "
        "(sum over observed months ÷ months observed × 12) — not annualised again.",
        f"paper_sheets_per_statement = {per_stmt:g} incl. letter window (team assumption).",
        f"paper_grams_per_sheet = {g_per:g} g (80 gsm A4, verified arithmetic).",
        "Emissions cover paper material production only — printing and postage "
        "are excluded (no factors in scope).",
    ]

    paper_sheets_est = _est(
        "paper_sheets", sheets, "sheets", "OK",
        f"{_g(stmts)} statements/year × {_g(per_stmt)} sheets/statement",
        {"paper_statements_12m": stmts, "paper_sheets_per_statement": per_stmt,
         "sheets_per_year": sheets},
        [f.ref("paper_sheets_per_statement")], common)

    em_formula = (f"{_g(sheets)} sheets × {_g(g_per)} g/sheet ÷ 1,000,000 "
                  f"= {_g(paper_t)} tonnes × {_g(paper_f)} kg CO2e/tonne")
    em = _est(
        "emissions_kg_co2e", avoided, "kg CO2e", "OK", em_formula,
        {"sheets_per_year": sheets, "paper_grams_per_sheet": g_per,
         "paper_kg_per_year": paper_kg, "paper_tonnes_per_year": paper_t,
         "paper_primary_production_factor": paper_f},
        [f.ref("paper_primary_production"), f.ref("paper_grams_per_sheet")], common)

    dig = _est(
        "digital_adoption", 1.0, "account switched to digital", "OK",
        "1 account switches from paper to digital statements",
        {"accounts_switched": 1}, [],
        ["Digital adoption is a service-quality metric, NOT a carbon reduction; "
         "reported separately and never added to emissions.",
         "Applies to the customer's statements, not to other banks' mail."])
    return [paper_sheets_est, em, dig]


# ----------------------------------------------------------------------
# demo
# ----------------------------------------------------------------------
def main() -> None:
    f = Factors.load()
    demo = {"fuel_type": "petrol", "has_vehicle": 1, "annual_mileage": 10000,
            "flag_conflict_ev_fuel": 0, "elec_kwh_12m": 3000, "gas_kwh_12m": 12000,
            "energy_months_observed": 12, "region": "London",
            "paper_statements_12m": 24, "paper_statements_last_month": 2}
    print("Worked example (real DESNZ 2026 factors):")
    for name, fn in [("GP01", gp01_ev), ("GP02", gp02_green_home),
                     ("GP03", gp03_solar), ("GP04", gp04_paperless)]:
        for e in fn(demo, f):
            print(f"  {name} {e.metric:16s} status={e.status:16s} "
                  f"value={e.value if e.value is None else round(e.value, 4)}")


if __name__ == "__main__":
    main()
