"""
tests/test_engine_recommender.py — assembly + results.db handoff.

Status logic is pinned: RULED_OUT beats everything and its impact is a
NOT_APPLICABLE skeleton (never computed); no scorer -> the gate passes but
the product is INSUFFICIENT_DATA; scorer -> RECOMMENDED only above BOTH
thresholds from thresholds.json (0.5/0.4 fallback only). Scorer CSV wires
json.loads of reason_codes / data_quality_codes / evidence_json. The db
round-trips through the frozen contract and carries the agreed P5 columns.
"""
import json
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from contracts.schema import (  # noqa: E402
    CustomerRecommendation, Status,
)
from engine.factors import AsRow, EmRow, Factors  # noqa: E402
from engine.recommender import (  # noqa: E402
    CONFIDENCE_MIN, RECOMMEND_THRESHOLD, _json_list, load_recommender_db,
    load_scorer, load_thresholds, recommend_all, recommend_one,
    write_results_db,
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
        "age": 44.0, "income_band_ord": 3.0,
        "flag_missing_energy": 0, "flag_missing_mileage": 0,
        "flag_missing_pref": 0, "flag_thin_history": 0,
        "flag_missing_demographics": 0,
    }
    base.update(over)
    return base


def score(prop=0.8, conf=0.8):
    return {p: {"propensity": prop, "confidence": conf,
                "reason_codes": ["HIGH_FUEL_SPEND"],
                "data_quality_codes": [],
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
        rec = recommend_one(facts(has_solar_pv=1), TEST_F, customer_id="C1")
        o = ops(rec)["GP03"]
        assert o.status == Status.RULED_OUT
        assert o.rule_out_codes == ["EXISTING_SOLAR"]
        assert o.action is None


class TestRuledOutImpact:
    def test_impact_is_not_applicable_not_computed(self):
        rec = recommend_one(facts(has_solar_pv=1), TEST_F, scores=score(),
                            customer_id="C1")
        o = ops(rec)["GP03"]
        assert o.status == Status.RULED_OUT
        assert len(o.impact) == 2  # emissions + energy skeletons
        for e in o.impact:
            assert e.status == "NOT_APPLICABLE"
            assert e.value is None
            assert "EXISTING_SOLAR" in e.assumptions[0]

    def test_non_ruled_out_products_still_computed(self):
        rec = recommend_one(facts(has_solar_pv=1), TEST_F, scores=score(),
                            customer_id="C1")
        em = [e for e in ops(rec)["GP01"].impact
              if e.metric == "emissions_kg_co2e"][0]
        assert em.status == "OK"
        assert em.value is not None

    def test_gp04_paperless_impact_na(self):
        rec = recommend_one(facts(paper_statements_last_month=0.0), TEST_F,
                            customer_id="C1")
        o = ops(rec)["GP04"]
        assert o.status == Status.RULED_OUT
        assert {e.metric for e in o.impact} == {
            "paper_sheets", "emissions_kg_co2e", "digital_adoption"}
        assert all(e.status == "NOT_APPLICABLE" for e in o.impact)


class TestThresholds:
    def test_fallback_defaults(self, tmp_path):
        t = load_thresholds(tmp_path / "nope.json")
        for pid in ("GP01", "GP02", "GP03", "GP04"):
            assert t[pid] == (RECOMMEND_THRESHOLD, CONFIDENCE_MIN)

    def test_ml_canonical_shape(self, tmp_path):
        # the real artifacts/thresholds.json from models.thresholds (FINAL)
        p = tmp_path / "thresholds.json"
        p.write_text(json.dumps({
            "method": "...", "max_share_recommended": 0.2,
            "products": {
                "GP01": {"threshold": 0.137, "val_f1": 0.303},
                "GP02": {"threshold": 0.147},
                "GP03": {"threshold": 0.171},
                "GP04": {"threshold": 0.415},
            },
        }))
        t = load_thresholds(p)
        assert t["GP01"] == (0.137, CONFIDENCE_MIN)
        assert t["GP02"] == (0.147, CONFIDENCE_MIN)
        assert t["GP03"] == (0.171, CONFIDENCE_MIN)
        assert t["GP04"] == (0.415, CONFIDENCE_MIN)

    def test_real_artifacts_file_if_present(self):
        from pathlib import Path as P
        real = P(__file__).resolve().parents[1] / "artifacts" / "thresholds.json"
        if not real.exists():
            pytest.skip("artifacts/thresholds.json not built yet")
        t = load_thresholds(real)
        for pid in ("GP01", "GP02", "GP03", "GP04"):
            prop, conf = t[pid]
            assert 0 < prop < 1
            assert conf == CONFIDENCE_MIN

    def test_legacy_flat_json(self, tmp_path):
        p = tmp_path / "thresholds.json"
        p.write_text(json.dumps({"propensity": 0.08}))
        t = load_thresholds(p)
        assert t["GP01"] == (0.08, CONFIDENCE_MIN)

    def test_broken_json_falls_back(self, tmp_path, capsys):
        p = tmp_path / "thresholds.json"
        p.write_text("{not json")
        t = load_thresholds(p)
        assert t["GP01"] == (RECOMMEND_THRESHOLD, CONFIDENCE_MIN)
        err = capsys.readouterr().err
        assert "WARNING" in err and "UNREADABLE" in err

    def test_missing_file_warns_loudly(self, tmp_path, capsys):
        t = load_thresholds(tmp_path / "nope.json")
        assert t["GP01"] == (RECOMMEND_THRESHOLD, CONFIDENCE_MIN)
        err = capsys.readouterr().err
        assert "WARNING" in err and "MISSING" in err

    def test_low_base_rate_threshold_recommends(self):
        # base rates are 5-20%: 0.08 must be enough when thresholds say so
        rec = recommend_one(facts(), TEST_F, scores=score(0.10, 0.6),
                            customer_id="C1",
                            thresholds={"GP01": (0.08, 0.35)})
        assert ops(rec)["GP01"].status == Status.RECOMMENDED
        # same numbers against fallback 0.5 would NOT recommend
        rec2 = recommend_one(facts(), TEST_F, scores=score(0.10, 0.6),
                             customer_id="C1")
        assert ops(rec2)["GP01"].status == Status.NOT_RECOMMENDED


class TestScorerCsv:
    def _csv(self, tmp_path, rows):
        p = tmp_path / "propensity_scores.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return p

    def test_load_and_parse_json_lists(self, tmp_path):
        p = self._csv(tmp_path, [{
            "customer_id": "C1", "product_id": "GP01", "split": "train",
            "propensity": 0.77, "propensity_uncalibrated": 0.81,
            "confidence": 0.66, "agreement": "", "completeness": "",
            "reason_codes": json.dumps(["HIGH_FUEL_SPEND", "EXISTING_VEHICLE"]),
            "data_quality_codes": json.dumps(["MISSING_MILEAGE"]),
            "evidence_json": json.dumps([{"code": "HIGH_FUEL_SPEND",
                                          "feature": "spend_fuel_12m",
                                          "value": 1800.0}]),
            "model_version": "gp01-lgbm-v0",
        }])
        scorer = load_scorer(p)
        s = scorer(facts())["GP01"]
        assert s["propensity"] == pytest.approx(0.77)
        assert s["reason_codes"] == ["HIGH_FUEL_SPEND", "EXISTING_VEHICLE"]
        assert s["data_quality_codes"] == ["MISSING_MILEAGE"]
        assert s["evidence"][0]["feature"] == "spend_fuel_12m"
        assert s["model_version"] == "gp01-lgbm-v0"

    def test_empty_strings_mean_no_codes(self, tmp_path):
        p = self._csv(tmp_path, [{
            "customer_id": "C1", "product_id": "GP01", "split": "train",
            "propensity": 0.5, "confidence": 0.5, "reason_codes": "",
            "data_quality_codes": "", "evidence_json": "[]",
            "model_version": "v0",
        }])
        s = load_scorer(p)(facts())["GP01"]
        assert s["reason_codes"] == []
        assert s["data_quality_codes"] == []
        assert s["evidence"] == []

    def test_missing_file_returns_none(self, tmp_path):
        assert load_scorer(tmp_path / "nope.csv") is None

    def test_score_dq_merged_into_opportunity(self, tmp_path):
        p = self._csv(tmp_path, [{
            "customer_id": "C1", "product_id": "GP01", "split": "val",
            "propensity": 0.9, "confidence": 0.9,
            "reason_codes": "[]",
            "data_quality_codes": json.dumps(["MISSING_ENERGY_DATA"]),
            "evidence_json": "[]", "model_version": "v0",
        }])
        rec = recommend_one(facts(), TEST_F,
                            scores=load_scorer(p)(facts()),
                            customer_id="C1")
        assert "MISSING_ENERGY_DATA" in ops(rec)["GP01"].data_quality_codes

    def test_json_list_helper(self):
        assert _json_list("") == []
        assert _json_list(None) == []
        assert _json_list(float("nan")) == []
        assert _json_list('["A"]') == ["A"]
        assert _json_list("{bad") == []
        assert _json_list('"scalar"') == []


class TestWithScorer:
    def test_high_propensity_and_confidence_recommended(self):
        rec = recommend_one(facts(), TEST_F, scores=score(0.8, 0.85),
                            customer_id="C1")
        o = ops(rec)["GP01"]
        assert o.status == Status.RECOMMENDED
        assert o.action == "Explore EV options"      # from data/reference/green_products.csv
        assert o.model_version == "test-v1"

    def test_low_propensity_not_recommended(self):
        rec = recommend_one(facts(), TEST_F, scores=score(0.2, 0.9),
                            customer_id="C1")
        assert ops(rec)["GP01"].status == Status.NOT_RECOMMENDED
        assert ops(rec)["GP01"].action is None

    def test_low_confidence_is_insufficient_data(self):
        # below CONFIDENCE_MIN we claim neither interest nor disinterest
        rec = recommend_one(facts(), TEST_F,
                            scores=score(0.9, CONFIDENCE_MIN - 0.1),
                            customer_id="C1")
        o = ops(rec)["GP01"]
        assert o.status == Status.INSUFFICIENT_DATA
        assert o.action is None
        assert o.propensity == pytest.approx(0.9)  # still auditable

    def test_confidence_boundary_inclusive(self):
        rec = recommend_one(facts(), TEST_F,
                            scores=score(RECOMMEND_THRESHOLD, CONFIDENCE_MIN),
                            customer_id="C1")
        assert ops(rec)["GP01"].status == Status.RECOMMENDED

    def test_review_flag_surfaces(self):
        rec = recommend_one(facts(fuel_type="electric",
                                  flag_conflict_ev_fuel=1),
                            TEST_F, scores=score(), customer_id="C1")
        assert ops(rec)["GP01"].needs_human_review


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
        assert rec.eligibility_note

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
        assert o.propensity is None


class TestResultsDb:
    META = {"C1": {"split": "train", "region": "London", "age": 44.0,
                   "income_band_ord": 3.0},
            "C2": {"split": "val", "region": "Wales", "age": None,
                   "income_band_ord": None}}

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

    def test_agreed_columns_present(self, tmp_path):
        db = tmp_path / "results.db"
        write_results_db(self._recs(), db, customer_meta=self.META,
                         run_meta={"feature_source": "test"})
        con = sqlite3.connect(db)
        try:
            cols = [r[1] for r in con.execute("PRAGMA table_info(opportunities)")]
            row = con.execute(
                "SELECT split, region, age, income_band_ord, emissions_status, "
                "emissions_kg_co2e, "
                "expected_kg_co2e_weighted, energy_kwh, energy_status, "
                "paper_sheets, digital_adoption "
                "FROM opportunities WHERE customer_id='C1' AND product_id='GP01'"
            ).fetchone()
            c2 = con.execute(
                "SELECT region, age FROM opportunities WHERE customer_id='C2'"
            ).fetchone()
        finally:
            con.close()
        # expected_emissions_kg_co2e removed: duplicate of emissions_kg_co2e.
        # P5 headline metric is expected_kg_co2e_weighted (propensity x kg).
        assert "expected_emissions_kg_co2e" not in cols
        for col in ("split", "region", "age", "income_band_ord",
                    "emissions_status",
                    "emissions_kg_co2e", "expected_kg_co2e_weighted",
                    "energy_kwh", "energy_status", "paper_sheets",
                    "digital_adoption"):
            assert col in cols
        assert row[0] == "train" and row[1] == "London"
        assert row[2] == 44.0 and row[3] == 3.0
        assert row[4] == "OK"
        assert row[5] == pytest.approx(1620.715, rel=1e-6)
        assert row[6] == pytest.approx(0.8 * 1620.715, rel=1e-6)  # prop x kg
        assert row[7] == pytest.approx(3300.0, rel=1e-9)
        assert row[8] == "OK"
        assert row[9] is None and row[10] is None  # paper/digital only GP04
        assert c2[0] == "Wales" and c2[1] is None

    def test_ruled_out_rows_have_null_metrics(self, tmp_path):
        db = tmp_path / "results.db"
        write_results_db(self._recs(), db, customer_meta=self.META)
        con = sqlite3.connect(db)
        try:
            row = con.execute(
                "SELECT emissions_status, emissions_kg_co2e, "
                "energy_kwh, energy_status FROM opportunities "
                "WHERE customer_id='C2' AND product_id='GP03'").fetchone()
        finally:
            con.close()
        assert row == ("NOT_APPLICABLE", None, None, "NOT_APPLICABLE")

    def test_review_flag_never_carries_action(self, tmp_path):
        # invariant: needs_human_review=1 => action IS NULL, always.
        # Build a CONFLICT_EV_WITH_FUEL_SPEND customer (gate sets review)
        # with high scores so GP01 would otherwise carry an action.
        f_conflict = facts(fuel_type="electric", flag_conflict_ev_fuel=1,
                           annual_mileage=15000)
        rec = recommend_one(f_conflict, TEST_F, scores=score(0.9, 0.9),
                            customer_id="CX")
        gp01 = ops(rec)["GP01"]
        assert gp01.needs_human_review
        assert gp01.status == Status.RECOMMENDED  # score alone would offer
        assert gp01.action is None                # ...but review blocks it
        db = tmp_path / "results.db"
        write_results_db(iter([rec]), db)
        con = sqlite3.connect(db)
        try:
            row = con.execute(
                "SELECT status, needs_human_review, action FROM opportunities "
                "WHERE customer_id='CX' AND product_id='GP01'").fetchone()
            violations = con.execute(
                "SELECT COUNT(*) FROM opportunities "
                "WHERE needs_human_review=1 AND action IS NOT NULL").fetchone()
        finally:
            con.close()
        assert violations[0] == 0
        assert row == ("RECOMMENDED", 1, None)

    def test_gp04_metric_columns(self, tmp_path):
        db = tmp_path / "results.db"
        write_results_db(self._recs(), db, customer_meta=self.META)
        con = sqlite3.connect(db)
        try:
            row = con.execute(
                "SELECT paper_sheets, digital_adoption FROM opportunities "
                "WHERE customer_id='C1' AND product_id='GP04'").fetchone()
        finally:
            con.close()
        assert row[0] == pytest.approx(72.0, rel=1e-9)
        assert row[1] == pytest.approx(1.0, rel=1e-9)

    def test_run_meta_written(self, tmp_path):
        db = tmp_path / "results.db"
        write_results_db(self._recs(), db,
                         run_meta={"feature_source": "unit-test",
                                   "thresholds_json": "{}"})
        con = sqlite3.connect(db)
        try:
            meta = dict(con.execute("SELECT key, value FROM run_meta"))
        finally:
            con.close()
        assert meta["feature_source"] == "unit-test"
        assert meta["n_customers"] == "2"
        assert meta["n_opportunities"] == "8"
        assert meta["generated_at"]
        assert meta["data_cutoff"]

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


class TestRecommendApi:
    """recommend(customer_id): P5's one-stop entry point."""

    @staticmethod
    def _mini_df(n):
        from engine.inputs import FEATURE_COLUMNS
        df = pd.DataFrame({c: [0] * n for c in FEATURE_COLUMNS})
        df["customer_id"] = [f"C{i}" for i in range(n)]
        df["fuel_type"] = "petrol"
        df["region"] = "London"
        df["annual_mileage"] = 10000.0
        df["age"] = 40.0
        return df

    @pytest.fixture()
    def bundle(self, tmp_path):
        from engine.recommender import _ONE_STOP
        _ONE_STOP.clear()
        feats = tmp_path / "features.csv"
        self._mini_df(2).to_csv(feats, index=False)  # C0, C1
        scores = tmp_path / "propensity_scores.csv"
        pd.DataFrame([{
            "customer_id": "C1", "product_id": "GP01", "split": "train",
            "propensity": 0.77, "confidence": 0.66,
            "reason_codes": json.dumps(["HIGH_FUEL_SPEND"]),
            "data_quality_codes": "[]", "evidence_json": "[]",
            "model_version": "gp01-lgbm-v1",
        }]).to_csv(scores, index=False)
        thr = tmp_path / "thresholds.json"
        thr.write_text(json.dumps({"products": {"GP01": {"threshold": 0.137}}}))
        yield {"features": feats, "scores": scores, "thresholds": thr}
        _ONE_STOP.clear()

    def test_recommend_loads_everything(self, bundle):
        from engine import recommender as R
        rec = R.recommend("C1", features_path=bundle["features"],
                          scores_path=bundle["scores"],
                          thresholds_path=bundle["thresholds"])
        assert rec.customer_id == "C1"
        gp01 = ops(rec)["GP01"]
        assert gp01.status == Status.RECOMMENDED
        assert gp01.propensity == pytest.approx(0.77)
        assert gp01.reason_codes == ["HIGH_FUEL_SPEND"]

    def test_unknown_customer_raises(self, bundle):
        from engine import recommender as R
        with pytest.raises(KeyError):
            R.recommend("NOPE", features_path=bundle["features"],
                        scores_path=bundle["scores"],
                        thresholds_path=bundle["thresholds"])

    def test_without_scores_insufficient(self, bundle):
        from engine import recommender as R
        rec = R.recommend("C0", features_path=bundle["features"],
                          scores_path=bundle["scores"].parent / "missing.csv",
                          thresholds_path=bundle["thresholds"])
        assert ops(rec)["GP01"].status == Status.INSUFFICIENT_DATA


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
