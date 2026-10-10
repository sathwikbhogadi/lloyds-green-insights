"""
engine.sensitivity — how much do the headline numbers move when a team
assumption or DESNZ factor moves?

Deterministic: real artifacts/features.csv, real reference factors, each
key input scaled x0.8 and x1.2 in isolation. Populations are the gate-passing,
computable customers per product (same rule the recommender uses).

Run: python -m engine.sensitivity
Writes: reports/carbon/sensitivity.csv + prints the table.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from engine.carbon import (  # noqa: E402
    gp01_ev, gp02_green_home, gp03_solar, gp04_paperless,
)
from engine.factors import AsRow, EmRow, Factors  # noqa: E402
from engine.inputs import load_features  # noqa: E402

SCALE = (0.8, 1.2)
# name -> ("emissions"|"assumptions", applies_to products)
VARIABLES: list[tuple[str, str, tuple[str, ...]]] = [
    ("petrol_average_biofuel_blend", "emissions", ("GP01",)),
    ("diesel_average_biofuel_blend", "emissions", ("GP01",)),
    ("natural_gas", "emissions", ("GP02",)),
    ("uk_grid_electricity_generation", "emissions", ("GP01", "GP02", "GP03")),
    ("uk_grid_electricity_td_losses", "emissions", ("GP01", "GP02", "GP03")),
    ("paper_primary_production", "emissions", ("GP04",)),
    ("petrol_litres_per_mile", "assumptions", ("GP01",)),
    ("diesel_litres_per_mile", "assumptions", ("GP01",)),
    ("hybrid_litres_per_mile", "assumptions", ("GP01",)),
    ("ev_kwh_per_mile", "assumptions", ("GP01",)),
    ("ev_charging_loss_factor", "assumptions", ("GP01",)),
    ("green_home_gas_saving_share", "assumptions", ("GP02",)),
    ("green_home_electricity_saving_share", "assumptions", ("GP02",)),
    ("solar_system_size_kwp", "assumptions", ("GP03",)),
    ("solar_self_consumption_share", "assumptions", ("GP03",)),
    ("paper_sheets_per_statement", "assumptions", ("GP04",)),
    ("paper_grams_per_sheet", "assumptions", ("GP04",)),
]
FN = {"GP01": gp01_ev, "GP02": gp02_green_home,
      "GP03": gp03_solar, "GP04": gp04_paperless}


def scaled(f: Factors, name: str, kind: str, k: float) -> Factors:
    em = dict(f.emissions)
    asu = dict(f.assumptions)
    if kind == "emissions":
        r = em[name]
        em[name] = EmRow(r.activity, r.unit, r.value * k, r.source, r.verified)
    else:
        r = asu[name]
        if name.startswith("solar_yield_"):
            asu[name] = AsRow(r.key, r.value * k, r.unit, r.source, r.verified)
        else:
            asu[name] = AsRow(r.key, r.value * k, r.unit, r.source, r.verified)
    return Factors(em, asu)


def scaled_all_yields(f: Factors, k: float) -> Factors:
    asu = dict(f.assumptions)
    for key, r in list(asu.items()):
        if key.startswith("solar_yield_"):
            asu[key] = AsRow(r.key, r.value * k, r.unit, r.source, r.verified)
    return Factors(f.emissions, asu)


def populations(frame) -> dict[str, list[dict]]:
    pops: dict[str, list[dict]] = {"GP01": [], "GP02": [], "GP03": [], "GP04": []}
    for _, facts in frame.iter_facts():
        if (facts.get("has_vehicle") == 1
                and facts.get("fuel_type") in ("petrol", "diesel", "hybrid")
                and pd.notna(facts.get("annual_mileage"))
                and facts.get("holds_gp01") != 1):
            pops["GP01"].append(facts)
        if (facts.get("home_owner") == 1 and facts.get("holds_gp02") != 1
                and (facts.get("energy_months_observed") or 0) >= 6
                and pd.notna(facts.get("elec_kwh_12m"))
                and pd.notna(facts.get("gas_kwh_12m"))):
            pops["GP02"].append(facts)
        if (facts.get("home_owner") == 1 and facts.get("has_solar_pv") != 1
                and facts.get("holds_gp03") != 1
                and pd.notna(facts.get("region"))):
            pops["GP03"].append(facts)
        last = facts.get("paper_statements_last_month")
        if (pd.notna(last) and float(last) > 0
                and pd.notna(facts.get("paper_statements_12m"))):
            pops["GP04"].append(facts)
    return pops


def total_kg(f: Factors, pid: str, rows: list[dict]) -> float:
    s = 0.0
    for facts in rows:
        for e in FN[pid](facts, f):
            if e.metric == "emissions_kg_co2e" and e.status == "OK":
                s += e.value
    return s


def main() -> None:
    frame = load_features(C.ROOT / "artifacts" / "features.csv")
    base_f = Factors.load()
    pops = populations(frame)
    print("Populations (gate-passing, computable):",
          {k: len(v) for k, v in pops.items()})
    base = {pid: total_kg(base_f, pid, rows) for pid, rows in pops.items()}
    print("Base total avoided kg CO2e/yr:",
          {pid: round(v, 1) for pid, v in base.items()})

    rows_out = []
    for name, kind, products in VARIABLES:
        for k in SCALE:
            f2 = scaled(base_f, name, kind, k)
            if name == "solar_system_size_kwp":
                pass  # size only, yields untouched
            deltas = {}
            for pid in products:
                if not pops[pid]:
                    deltas[pid] = 0.0
                    continue
                tot = total_kg(f2, pid, pops[pid])
                deltas[pid] = (tot - base[pid]) / base[pid] * 100 if base[pid] else 0.0
            # all-region yield sweep handled separately below
            row = {"variable": name, "kind": kind, "scale": k, **{
                f"pct_{pid}": round(deltas.get(pid, float("nan")), 2)
                for pid in ("GP01", "GP02", "GP03", "GP04")}}
            rows_out.append(row)
            shown = ", ".join(f"{p}: {d:+.1f}%" for p, d in deltas.items())
            print(f"  {name:42s} x{k:.1f}  {shown}")

    for k in SCALE:
        f2 = scaled_all_yields(base_f, k)
        tot = total_kg(f2, "GP03", pops["GP03"])
        pct = (tot - base["GP03"]) / base["GP03"] * 100 if base["GP03"] else 0.0
        rows_out.append({"variable": "solar_yield_* (all regions)", "kind": "assumptions",
                         "scale": k, "pct_GP01": "", "pct_GP02": "",
                         "pct_GP03": round(pct, 2), "pct_GP04": ""})
        print(f"  {'solar_yield_* (all regions)':42s} x{k:.1f}  GP03: {pct:+.1f}%")

    out = C.ROOT / "reports" / "carbon" / "sensitivity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["variable", "kind", "scale",
                                           "pct_GP01", "pct_GP02", "pct_GP03",
                                           "pct_GP04"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
