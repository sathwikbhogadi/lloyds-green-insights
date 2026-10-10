"""
tests/test_engine_carbon.py — deterministic impact tests (FR4).

Injected factors pin every expected number: editing the CSVs can never break
these tests, and each formula's arithmetic is verified to full precision.
Edge cases (missing mileage, thin history, paperless, unknown region, EV
conflict) must return the agreed status — never a guessed number.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.schema import ImpactEstimate  # noqa: E402
from engine.carbon import (  # noqa: E402
    gp01_ev, gp02_green_home, gp03_solar, gp04_paperless,
)
from engine.factors import AsRow, EmRow, Factors  # noqa: E402


# ----------------------------------------------------------------------
# injected factors — 2026-corrected DESNZ values + documented assumptions
# ----------------------------------------------------------------------
def _em(name: str, value: float) -> EmRow:
    return EmRow(activity=name, unit="unit", value=value,
                 source="DESNZ 2026 (test injection)", verified=True)


def _as(key: str, value: float) -> AsRow:
    return AsRow(key=key, value=value, unit="unit",
                 source="team assumption (test injection)", verified=False)


TEST_F = Factors(
    emissions={
        "petrol_average_biofuel_blend": _em("petrol_average_biofuel_blend", 2.075),
        "diesel_average_biofuel_blend": _em("diesel_average_biofuel_blend", 2.58354),
        "natural_gas": _em("natural_gas", 0.18231),
        "uk_grid_electricity_generation": _em("uk_grid_electricity_generation", 0.13096),
        "uk_grid_electricity_td_losses": _em("uk_grid_electricity_td_losses", 0.01299),
        "paper_primary_production": _em("paper_primary_production", 1343.59114),
    },
    assumptions={
        "petrol_litres_per_mile": _as("petrol_litres_per_mile", 0.101),
        "diesel_litres_per_mile": _as("diesel_litres_per_mile", 0.09),
        "hybrid_litres_per_mile": _as("hybrid_litres_per_mile", 0.06),
        "ev_kwh_per_mile": _as("ev_kwh_per_mile", 0.30),
        "ev_charging_loss_factor": _as("ev_charging_loss_factor", 1.10),
        "solar_system_size_kwp": _as("solar_system_size_kwp", 4.0),
        "solar_self_consumption_share": _as("solar_self_consumption_share", 0.5),
        "solar_yield_London": _as("solar_yield_London", 930.0),
        "solar_yield_Scotland": _as("solar_yield_Scotland", 850.0),
        "green_home_gas_saving_share": _as("green_home_gas_saving_share", 0.15),
        "green_home_electricity_saving_share": _as("green_home_electricity_saving_share", 0.05),
        "paper_sheets_per_statement": _as("paper_sheets_per_statement", 3.0),
        "paper_grams_per_sheet": _as("paper_grams_per_sheet", 4.99),
    },
)

# pinned arithmetic (grid+td = 0.14395)
GP01_BASELINE = 10000 * 0.101 * 2.075            # 2095.75
GP01_PROJECT = 10000 * 0.30 * 1.10 * 0.14395     # 475.035
GP01_AVOIDED = GP01_BASELINE - GP01_PROJECT      # 1620.715
GP02_AVOIDED = 12000 * 0.15 * 0.18231 + 3000 * 0.05 * 0.14395  # 349.7505
GP03_AVOIDED = 4.0 * 930.0 * 0.14395             # 535.494
GP04_SHEETS = 24 * 3.0                           # 72
GP04_KG = GP04_SHEETS * 4.99 / 1000.0            # 0.35928 kg paper
GP04_AVOIDED = (GP04_KG / 1000.0) * 1343.59114   # kg CO2e


def facts(**over):
    base = {
        "fuel_type": "petrol", "has_vehicle": 1, "annual_mileage": 10000,
        "flag_conflict_ev_fuel": 0,
        "elec_kwh_12m": 3000.0, "gas_kwh_12m": 12000.0,
        "energy_months_observed": 12,
        "region": "London",
        "paper_statements_12m": 24.0,
        "paper_statements_last_month": 2.0,
    }
    base.update(over)
    return base


def by_metric(ests, metric: str) -> ImpactEstimate:
    hits = [e for e in ests if e.metric == metric]
    assert hits, f"no {metric} in {[e.metric for e in ests]}"
    return hits[0]


# ----------------------------------------------------------------------
# GP01 — EV finance
# ----------------------------------------------------------------------
class TestGP01:
    def test_petrol_avoided(self):
        em = by_metric(gp01_ev(facts(), TEST_F), "emissions_kg_co2e")
        assert em.status == "OK"
        assert em.value == pytest.approx(GP01_AVOIDED, rel=1e-9)
        assert em.value == pytest.approx(1620.715, rel=1e-9)
        assert em.unit == "kg CO2e"
        assert em.horizon == "per year"

    def test_petrol_baseline_and_project_in_inputs(self):
        em = by_metric(gp01_ev(facts(), TEST_F), "emissions_kg_co2e")
        assert em.inputs["baseline_kg"] == pytest.approx(GP01_BASELINE, rel=1e-9)
        assert em.inputs["project_kg"] == pytest.approx(GP01_PROJECT, rel=1e-9)
        assert ("2.075" in em.formula and "0.13096" in em.formula
                and "0.01299" in em.formula)  # both grid components shown

    def test_energy_tradeoff_reported_separately(self):
        en = by_metric(gp01_ev(facts(), TEST_F), "energy_kwh")
        assert en.status == "OK"
        assert en.value == pytest.approx(3300.0, rel=1e-9)
        assert en.value > 0  # extra EV charging demand, not a saving

    def test_missing_mileage_insufficient(self):
        ests = gp01_ev(facts(annual_mileage=None), TEST_F)
        for e in ests:
            assert e.status == "INSUFFICIENT_DATA"
            assert e.value is None
        assert any("mileage" in a.lower() or "annual_mileage" in a
                   for a in by_metric(ests, "emissions_kg_co2e").assumptions)

    def test_no_vehicle_not_applicable(self):
        ests = gp01_ev(facts(fuel_type="none", has_vehicle=0), TEST_F)
        assert all(e.status == "NOT_APPLICABLE" for e in ests)
        assert all(e.value is None for e in ests)

    def test_has_vehicle_zero_not_applicable(self):
        ests = gp01_ev(facts(has_vehicle=0), TEST_F)
        assert by_metric(ests, "emissions_kg_co2e").status == "NOT_APPLICABLE"

    def test_ev_with_fuel_conflict_insufficient(self):
        ests = gp01_ev(facts(fuel_type="electric", flag_conflict_ev_fuel=1), TEST_F)
        assert all(e.status == "INSUFFICIENT_DATA" for e in ests)

    def test_ev_without_conflict_not_applicable(self):
        ests = gp01_ev(facts(fuel_type="electric"), TEST_F)
        assert all(e.status == "NOT_APPLICABLE" for e in ests)

    def test_diesel_uses_diesel_factor(self):
        em = by_metric(gp01_ev(facts(fuel_type="diesel"), TEST_F), "emissions_kg_co2e")
        baseline = 10000 * 0.09 * 2.58354
        assert em.value == pytest.approx(baseline - GP01_PROJECT, rel=1e-9)
        assert em.inputs["fuel_factor_name"] == "diesel_average_biofuel_blend"

    def test_hybrid_uses_petrol_factor_and_hybrid_lpm(self):
        em = by_metric(gp01_ev(facts(fuel_type="hybrid"), TEST_F), "emissions_kg_co2e")
        baseline = 10000 * 0.06 * 2.075
        assert em.value == pytest.approx(baseline - GP01_PROJECT, rel=1e-9)
        assert em.inputs["fuel_factor_name"] == "petrol_average_biofuel_blend"
        assert em.inputs["litres_per_mile"] == pytest.approx(0.06)

    def test_factors_refs_populated(self):
        em = by_metric(gp01_ev(facts(), TEST_F), "emissions_kg_co2e")
        names = [r.activity for r in em.factors]
        assert "petrol_average_biofuel_blend" in names
        assert "uk_grid_electricity_generation" in names
        assert "uk_grid_electricity_td_losses" in names


# ----------------------------------------------------------------------
# GP02 — Green home loan
# ----------------------------------------------------------------------
class TestGP02:
    def test_ok_avoided_and_energy(self):
        ests = gp02_green_home(facts(), TEST_F)
        em = by_metric(ests, "emissions_kg_co2e")
        en = by_metric(ests, "energy_kwh")
        assert em.status == "OK"
        assert em.value == pytest.approx(GP02_AVOIDED, rel=1e-9)
        assert em.value == pytest.approx(349.7505, rel=1e-9)
        assert en.status == "OK"
        assert en.value == pytest.approx(1950.0, rel=1e-9)  # 1800 gas + 150 elec

    def test_thin_history_insufficient(self):
        ests = gp02_green_home(facts(energy_months_observed=3), TEST_F)
        assert all(e.status == "INSUFFICIENT_DATA" for e in ests)
        assert all(e.value is None for e in ests)

    def test_no_energy_data_insufficient(self):
        ests = gp02_green_home(
            facts(energy_months_observed=0, elec_kwh_12m=None, gas_kwh_12m=None),
            TEST_F)
        assert all(e.status == "INSUFFICIENT_DATA" for e in ests)

    def test_electric_heated_home_gas_zero(self):
        em = by_metric(gp02_green_home(facts(gas_kwh_12m=0.0), TEST_F),
                       "emissions_kg_co2e")
        assert em.status == "OK"
        assert em.value == pytest.approx(150 * 0.14395, rel=1e-9)

    def test_inputs_carried(self):
        em = by_metric(gp02_green_home(facts(), TEST_F), "emissions_kg_co2e")
        assert em.inputs["gas_saved_kwh"] == pytest.approx(1800.0, rel=1e-9)
        assert em.inputs["elec_saved_kwh"] == pytest.approx(150.0, rel=1e-9)


# ----------------------------------------------------------------------
# GP03 — Solar finance
# ----------------------------------------------------------------------
class TestGP03:
    def test_london_ok(self):
        ests = gp03_solar(facts(), TEST_F)
        em = by_metric(ests, "emissions_kg_co2e")
        assert em.status == "OK"
        assert em.value == pytest.approx(GP03_AVOIDED, rel=1e-9)
        assert em.value == pytest.approx(535.494, rel=1e-9)
        assert em.inputs["generation_kwh"] == pytest.approx(3720.0, rel=1e-9)

    def test_london_energy_self_consumption(self):
        en = by_metric(gp03_solar(facts(), TEST_F), "energy_kwh")
        assert en.status == "OK"
        assert en.value == pytest.approx(1860.0, rel=1e-9)  # 3720 * 0.5

    def test_energy_capped_by_home_usage(self):
        en = by_metric(gp03_solar(facts(elec_kwh_12m=1000.0), TEST_F), "energy_kwh")
        assert en.value == pytest.approx(1000.0, rel=1e-9)

    def test_scotland_uses_scotland_yield(self):
        em = by_metric(gp03_solar(facts(region="Scotland"), TEST_F),
                       "emissions_kg_co2e")
        assert em.value == pytest.approx(4.0 * 850.0 * 0.14395, rel=1e-9)

    def test_unknown_region_insufficient(self):
        ests = gp03_solar(facts(region="Atlantis"), TEST_F)
        assert all(e.status == "INSUFFICIENT_DATA" for e in ests)
        assert all(e.value is None for e in ests)

    def test_missing_region_insufficient(self):
        ests = gp03_solar(facts(region=None), TEST_F)
        assert all(e.status == "INSUFFICIENT_DATA" for e in ests)

    def test_missing_elec_emissions_ok_energy_insufficient(self):
        ests = gp03_solar(facts(elec_kwh_12m=None), TEST_F)
        assert by_metric(ests, "emissions_kg_co2e").status == "OK"
        assert by_metric(ests, "energy_kwh").status == "INSUFFICIENT_DATA"
        assert by_metric(ests, "energy_kwh").value is None


# ----------------------------------------------------------------------
# GP04 — Paperless
# ----------------------------------------------------------------------
class TestGP04:
    def test_ok_three_metrics(self):
        ests = gp04_paperless(facts(), TEST_F)
        assert len(ests) == 3
        sheets = by_metric(ests, "paper_sheets")
        em = by_metric(ests, "emissions_kg_co2e")
        dig = by_metric(ests, "digital_adoption")
        assert sheets.status == "OK"
        assert sheets.value == pytest.approx(GP04_SHEETS, rel=1e-9)
        assert sheets.value == pytest.approx(72.0, rel=1e-9)
        assert em.status == "OK"
        assert em.value == pytest.approx(GP04_AVOIDED, rel=1e-6)
        assert em.value == pytest.approx(0.48272542478, rel=1e-6)
        assert dig.status == "OK"
        assert dig.value == pytest.approx(1.0, rel=1e-9)
        assert dig.unit == "account switched to digital"

    def test_already_paperless_not_applicable(self):
        ests = gp04_paperless(facts(paper_statements_last_month=0.0), TEST_F)
        assert len(ests) == 3
        assert all(e.status == "NOT_APPLICABLE" for e in ests)
        assert all(e.value is None for e in ests)

    def test_no_digital_usage_rows_insufficient(self):
        ests = gp04_paperless(facts(paper_statements_12m=None), TEST_F)
        assert len(ests) == 3
        assert all(e.status == "INSUFFICIENT_DATA" for e in ests)

    def test_statements_already_annualised_not_scaled_again(self):
        # 24 is already the annual figure even if observed over 3 months
        sheets = by_metric(gp04_paperless(
            facts(paper_statements_12m=24.0, months_observed=3), TEST_F),
            "paper_sheets")
        assert sheets.value == pytest.approx(72.0, rel=1e-9)

    def test_kg_paper_in_inputs_not_a_metric(self):
        ests = gp04_paperless(facts(), TEST_F)
        em = by_metric(ests, "emissions_kg_co2e")
        assert em.inputs["paper_kg_per_year"] == pytest.approx(GP04_KG, rel=1e-9)
        assert {e.metric for e in ests} == {"paper_sheets", "emissions_kg_co2e",
                                            "digital_adoption"}


# ----------------------------------------------------------------------
# contract & methodology invariants (all four products)
# ----------------------------------------------------------------------
class TestContract:
    @staticmethod
    def _all_ests():
        f = facts()
        return (gp01_ev(f, TEST_F) + gp02_green_home(f, TEST_F)
                + gp03_solar(f, TEST_F) + gp04_paperless(f, TEST_F)
                + gp01_ev(facts(annual_mileage=None), TEST_F)
                + gp03_solar(facts(region=None), TEST_F))

    def test_every_estimate_is_contract_object(self):
        for e in self._all_ests():
            assert isinstance(e, ImpactEstimate)

    def test_ok_has_value_others_none(self):
        for e in self._all_ests():
            if e.status == "OK":
                assert e.value is not None
            else:
                assert e.value is None

    def test_metrics_limited_to_allowed_set(self):
        allowed = {"emissions_kg_co2e", "energy_kwh", "paper_sheets",
                   "digital_adoption"}
        assert {e.metric for e in self._all_ests()} <= allowed

    def test_no_total_impact_metric(self):
        # digital adoption / paper / energy are NEVER summed into a carbon total
        assert not any(e.metric == "total_impact" for e in self._all_ests())

    def test_methodology_and_formula_present(self):
        for e in self._all_ests():
            assert e.methodology
            assert e.formula
            if e.status == "OK":
                assert e.assumptions

    def test_missing_inputs_named_in_assumptions(self):
        for e in gp01_ev(facts(annual_mileage=None), TEST_F):
            assert any("annual_mileage" in a for a in e.assumptions)


# ----------------------------------------------------------------------
# smoke test against the real CSVs (loose: statuses only)
# ----------------------------------------------------------------------
class TestRealFactorsSmoke:
    def test_statuses_with_real_csvs(self):
        from engine.factors import Factors as F
        real = F.load()
        f = facts()
        assert by_metric(gp01_ev(f, real), "emissions_kg_co2e").status == "OK"
        assert by_metric(gp02_green_home(f, real), "emissions_kg_co2e").status == "OK"
        assert by_metric(gp03_solar(f, real), "emissions_kg_co2e").status == "OK"
        assert by_metric(gp04_paperless(f, real), "emissions_kg_co2e").status == "OK"
        # solar T&D consistency (A3): grid+T&D applied, so > generation*grid alone
        em = by_metric(gp03_solar(f, real), "emissions_kg_co2e")
        grid = real.em("uk_grid_electricity_generation")
        td = real.em("uk_grid_electricity_td_losses")
        gen = real.val("solar_system_size_kwp") * real.val("solar_yield_London")
        assert em.value == pytest.approx(gen * (grid + td), rel=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
