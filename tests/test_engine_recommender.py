"""
tests/test_engine_recommender.py — assembly + results.db handoff.

Status logic is pinned: RULED_OUT beats everything; no scorer -> the gate
passes but the product is INSUFFICIENT_DATA (we never invent interest);
scorer -> RECOMMENDED only above BOTH thresholds. The db round-trips through
the frozen contract.
"""
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from contracts.schema import (  # noqa: E402
    CustomerRecommendation, Status,
)
from engine.factors import AsRow, EmRow, Factors  # noqa: E402
from engine.recommender import (  # noqa: E402
    CONFIDENCE_MIN, RECOMMEND_THRESHOLD, load_recommender_db,
    recommend_all, recommend_one, write_results_db,
)

TEST_F = Factors(
    emissions={
        "petrol_average_biofuel_blend": EmRow("petrol_average_biofuel_blend", "L", 2.075, "DESNZ", True),
        "diesel_average_biofuel_blend": EmRow("diesel_average_biofuel_blend", "L", 2.58354, "DESNZ", True),
        "natural_gas": EmRow("natural_gas", "kWh", 0.18231, "DESNZ", True),
        "uk_grid_electricity_generation": EmRow("uk_grid_electricity_generation", "kWh", 0.13096, "DESNZ", True),
        "uk_grid_electricity_td_losses": EmRow("uk_grid_electricity_td_losses", "kWh", 0.01299, "DESNZ", True),
        "paper_primary_production": EmRow("paper_primary_production", "t", 1343.59114, "DESNZ", True),
    },
    assumptions={
        "petrol_litres_per_mile": AsRow("petrol_litres_per_mile", 0.101, "L/mi", "team", False),
        "diesel_litres_per_mile": AsRow("diesel_litres_per_mile", 0.09, "L/mi", "team", False),
        "hybrid_litres_per_mile": AsRow("hybrid_litres_per_mile", 0.06, "L/mi", "team", False),
        "ev_kwh_per_mile": AsRow("ev_kwh_per_mile", 0.30, "kWh/mi", "team", False),
        "ev_charging_loss_factor": AsRow("ev_charging_loss_factor", 1.10, "x", "team", False),
        "solar_system_size_kwp": AsRow("solar_system_size_kwp", 4.0, "kWp", "team", False),
        "solar_self_consumption_share": AsRow("solar_self_consumption_share", 0.5, "x", "team", False),
        "solar_yield_London": AsRow("solar_yield_London", 930.0, "kWh/kWp", "PVGIS", False),
        "green_home_gas_saving_share": AsRow("green_home_gas_saving_share", 0.15, "x", "team", False),
        "green_home_electricity_saving_share": AsRow("green_home_electricity_saving_share", 0.05, "x", "team", False),
        "paper_sheets_per_statement": AsRow("paper_sheets_per_statement", 3.0, "sheets", "team", False),
        "paper_grams_per_sheet": AsRow("paper_grams_per_sheet", 4.99, "g", "verified", True),
    },
)

TS = {"transactions": date(2026, 3, 30), "energy_usage": date(2026, 3, 1),
      "digital_usage": date(2026, 3, 1), "products": date(2026, 3, 30),
      "customers": date(2026, 3, 31), "vehicles": date(2026, 3, 31)}


def facts(**over):
    base = {
        "customer_id": "C1", "fuel_type": "petrol", "has_vehicle": 1,
        "annual_mileage": 10000, "flag_conflict_ev_fuel": 0, "home_owner": 1,
        "has_solar_pv": 0, "holds_gp01": 0, "holds_gp02": 0, "holds_gp03": 0,
        "paper_statements_last_month": 2.0, "paper_statements_12m": 24.0,
        "elec_kwh_12m": 3000.0, "gas_kwh_12m": 12000.0,
        "energy_months_observed": 12, "region": "London",
        "flag_missing_energy": 0, "flag_missing_mileage": 0,
        "flag_missing_pref": 0, "flag_thin_history": 0,
        "flag_missing_demographics": 0,
    }
    base.update(over)
    return base


def score(prop=0.8, conf=0.8):
    return {p: {"propensity": prop, "confidence": conf,
                "reason_codes": ["HIGH_FUEL_SPEND"],
                "evidence": [], "model_version": "test-v1"}
            for p in ("GP01", "GP02", "GP03", "GP04")}


def ops(rec):
    return {o.product_id: o for o in rec.opportunities}


class TestNoScorer:
    def test_gate_passing_without_model_is_insufficient_data(self):
        rec = recommend_one(facts(), TEST_F, scores=None, customer_id="C1")
        assert len(rec.opportunities) == 4
        for o in rec.opportunities:
            assert o.status == Status.INSUFFICIENT_DATA
            assert o.propensity is None and o.action is None

    def test_ruled_out_beats_missing_model(self):
        rec = recommend_one(facts(has_solar_pv=1), TEST_F,
                            customer_id="C1")
        o = ops(rec)["GP03"]
        assert o.status == Status.RULED_OUT
        assert o.rule_out_codes == ["EXISTING_SOLAR"]
        assert o.action is None


class TestWithScorer:
    def test_high_propensity_and_confidence_recommended(self):
        rec = recommend_one(facts(), TEST_F, scores=score(0.8, 0.85),
                            customer_id="C1")
        o = ops(rec)["GP01"]
        assert o.status == Status.RECOMMENDED
        assert o.action == "Explore EV finance"
        assert o.model_version == "test-v1"

    def test_low_propensity_not_recommended(self):
        rec = recommend_one(facts(), TEST_F, scores=score(0.2, 0.9),
                            customer_id="C1")
        assert ops(rec)["GP01"].status == Status.NOT_RECOMMENDED
        assert ops(rec)["GP01"].action is None

    def test_low_confidence_not_recommended(self):
        rec = recommend_one(facts(), TEST_F,
                            scores=score(0.9, CONFIDENCE_MIN - 0.1),
                            customer_id="C1")
        assert ops(rec)["GP01"].status == Status.NOT_RECOMMENDED

    def test_threshold_boundary(self):
        rec = recommend_one(facts(), TEST_F,
                            scores=score(RECOMMEND_THRESHOLD, CONFIDENCE_MIN),
                            customer_id="C1")
        assert ops(rec)["GP01"].status == Status.RECOMMENDED

    def test_review_flag_surfaces(self):
        rec = recommend_one(facts(fuel_type="electric",
                                  flag_conflict_ev_fuel=1),
                            TEST_F, scores=score(), customer_id="C1")
        o = ops(rec)["GP01"]
        assert o.needs_human_review
        assert o.status == Status.NOT_RECOMMENDED or o.status == Status.RECOMMENDED


class TestAssembly:
    def test_contract_roundtrip(self):
        rec = recommend_one(facts(), TEST_F, scores=score(),
                            customer_id="C1",
                            data_timestamps=TS,
                            generated_at=datetime(2026, 10, 10, 7, 0, 0))
        again = CustomerRecommendation.model_validate_json(rec.model_dump_json())
        assert again.customer_id == "C1"
        assert len(again.opportunities) == 4

    def test_metadata_propagates(self):
        rec = recommend_one(facts(), TEST_F, customer_id="C9",
                            data_cutoff=date(2026, 3, 31),
                            data_timestamps=TS,
                            generated_at=datetime(2026, 10, 10, 7, 0, 0))
        assert rec.data_cutoff == date(2026, 3, 31)
        assert rec.data_timestamps == TS
        assert rec.generated_at == datetime(2026, 10, 10, 7, 0, 0)
        assert rec.eligibility_note  # frozen disclaimer present

    def test_impact_attached_even_for_ruled_out(self):
        rec = recommend_one(facts(has_solar_pv=1), TEST_F, customer_id="C1")
        o = ops(rec)["GP03"]
        assert o.status == Status.RULED_OUT
        assert any(e.metric == "emissions_kg_co2e" and e.status == "OK"
                   for e in o.impact)

    def test_dq_codes_unioned_at_customer_level(self):
        rec = recommend_one(facts(flag_missing_mileage=1, flag_missing_pref=1),
                            TEST_F, customer_id="C1")
        assert "MISSING_MILEAGE" in rec.customer_data_quality_codes
        assert "MISSING_SUSTAINABILITY_PREFERENCE" in rec.customer_data_quality_codes

    def test_recommended_never_ruled_out(self):
        rec = recommend_one(facts(holds_gp02=1), TEST_F, scores=score(),
                            customer_id="C1")
        o = ops(rec)["GP02"]
        assert o.status == Status.RULED_OUT
        assert o.propensity is None  # gate runs before scoring


class TestResultsDb:
    def _recs(self):
        f1 = facts()
        f2 = facts(fuel_type="electric", has_solar_pv=1)
        for f, cid in ((f1, "C1"), (f2, "C2")):
            yield recommend_one(f, TEST_F, scores=score(), customer_id=cid,
                                data_timestamps=TS,
                                generated_at=datetime(2026, 10, 10, 7, 0, 0))

    def test_write_and_load(self, tmp_path):
        db = tmp_path / "results.db"
        stats = write_results_db(self._recs(), db)
        assert stats["customers"] == 2
        assert stats["opportunities"] == 8
        rec = load_recommender_db(db)
        assert isinstance(rec, CustomerRecommendation)

    def test_tables_and_rows(self, tmp_path):
        db = tmp_path / "results.db"
        write_results_db(self._recs(), db)
        con = sqlite3.connect(db)
        try:
            n_rec = con.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
            n_opp = con.execute("SELECT COUNT(*) FROM opportunities").fetchone()[0]
            # C2 solar owner: GP03 ruled out in the flattened table
            row = con.execute(
                "SELECT status, rule_out_codes, impact_primary FROM opportunities "
                "WHERE customer_id='C2' AND product_id='GP03'").fetchone()
        finally:
            con.close()
        assert n_rec == 2 and n_opp == 8
        assert row[0] == "RULED_OUT"
        assert "EXISTING_SOLAR" in row[1]
        assert row[2] is not None  # impact still auditable

    def test_rerun_replaces(self, tmp_path):
        db = tmp_path / "results.db"
        write_results_db(self._recs(), db)
        stats = write_results_db(self._recs(), db)
        assert stats["customers"] == 2  # not doubled

    def test_recommender_all_streams(self):
        class MiniFrame:
            data_cutoff = C.CUTOFF_DATE
            data_timestamps = TS

            def iter_facts(self):
                yield "C1", facts()
                yield "C2", facts(holds_gp01=1)

        recs = list(recommend_all(MiniFrame(), TEST_F, scorer=None))
        assert [r.customer_id for r in recs] == ["C1", "C2"]
        assert ops(recs[1])["GP01"].status == Status.RULED_OUT


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
