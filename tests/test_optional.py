"""Optional products GP05 Green Investments / GP06 Green Loans (models/optional.py + API). Run: pytest tests/test_optional.py"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from contracts.reason_codes import REASON_CODES, RULE_OUT_CODES  # noqa: E402
from contracts.schema import Opportunity, OpportunityResult, PRODUCT_ID  # noqa: E402
from models import optional as O  # noqa: E402

RESULTS = ROOT / "artifacts" / "optional_results.csv"
needs_results = pytest.mark.skipif(not RESULTS.exists(), reason="needs python -m models.optional")


def test_contract_knows_optional_products():
    assert PRODUCT_ID[Opportunity.GREEN_INVESTMENTS] == "GP05" and PRODUCT_ID[Opportunity.GREEN_LOANS] == "GP06"
    assert set(C.OPTIONAL_PRODUCTS) == {"GP05", "GP06"} and not set(C.OPTIONAL_PRODUCTS) & set(C.REQUIRED_PRODUCTS)
    for pid, codes in O.CODES.items():
        assert set(codes) <= set(REASON_CODES) and set(sum(codes.values(), [])) <= set(O.FEATURES[pid])
    assert "NO_ELIGIBLE_USE_CASE" in RULE_OUT_CODES


def test_no_forbidden_or_label_features():
    from models.propensity import FORBIDDEN
    for cols in O.FEATURES.values():
        assert not set(cols) & (FORBIDDEN | {"eligible_green_use_case"})


def test_rule_outs():
    f = pd.DataFrame({"eligible_green_use_case": [1, 0]})
    assert O.rule_outs(f, "GP06").tolist() == [None, "NO_ELIGIBLE_USE_CASE"]
    assert O.rule_outs(f, "GP05").isna().all()


@pytest.fixture(scope="module")
def results():
    return pd.read_csv(RESULTS)


@needs_results
def test_every_row_is_a_valid_contract(results):
    assert set(results["product_id"]) == {"GP05", "GP06"}
    assert results.groupby("product_id")["customer_id"].nunique().nunique() == 1   # every customer, both products
    for row in results.itertuples():
        o = OpportunityResult.model_validate_json(row.result_json)
        assert o.product_id == row.product_id and o.status.value == row.status


@needs_results
def test_statuses_follow_the_rules(results):
    thr = json.loads((ROOT / "artifacts" / "optional_thresholds.json").read_text())
    for row in results.itertuples():
        o = json.loads(row.result_json)
        if row.status == "RULED_OUT":
            assert row.product_id == "GP06" and o["action"] is None and o["rule_out_codes"] == ["NO_ELIGIBLE_USE_CASE"]
            continue
        assert (o["action"] is not None) == (row.status == "RECOMMENDED")
        if row.status == "INSUFFICIENT_DATA":
            assert row.confidence < O.CONFIDENCE_MIN
        else:
            assert row.confidence >= O.CONFIDENCE_MIN
            t = thr["products"][row.product_id]["threshold"]
            if abs(row.propensity - t) > 1e-4:          # stored propensity is rounded to 4 dp
                assert (row.propensity >= t) == (row.status == "RECOMMENDED")
        assert set(o["reason_codes"]) <= set(O.CODES[row.product_id])
        assert {e["code"] for e in o["evidence"]} <= set(o["reason_codes"])


@needs_results
def test_gp05_impact_is_never_a_number(results):
    gp05 = results[results["product_id"] == "GP05"]
    assert gp05["emissions_kg_co2e"].isna().all() and (gp05["emissions_status"] == "INSUFFICIENT_DATA").all()


@needs_results
def test_gp06_numbers_only_with_stated_assumption(results):
    for row in results[results["emissions_status"] == "OK"].itertuples():
        o = json.loads(row.result_json)
        assert row.product_id == "GP06" and o["impact"][0]["assumptions"][0] == O.GP06_ASSUMPTION
        assert o["impact"][0]["inputs"]["spend_home_improvement_12m"] > 0


@needs_results
def test_core_results_untouched(results):
    """Optional products never appear in the required products' outputs."""
    scores = pd.read_csv(ROOT / "artifacts" / "propensity_scores.csv", usecols=["product_id"])
    assert set(scores["product_id"]) == set(C.REQUIRED_PRODUCTS)


NEEDED = [ROOT / "artifacts" / f for f in ("features.csv", "propensity_scores.csv", "thresholds.json",
                                            "results.db", "optional_results.csv")]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the built artifacts")
def test_api_optional():
    os.environ["GEMINI_API_KEY"] = ""   # never call the real LLM in tests
    os.environ["GOOGLE_API_KEY"] = ""
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        r = c.get("/customers/c23268/optional")
        assert r.status_code == 200
        body = r.json()
        assert body["customer_id"] == "C23268"
        assert [o["product_id"] for o in body["opportunities"]] == ["GP05", "GP06"]
        rec = c.get("/customers/C23268/recommendation").json()
        assert {o["product_id"] for o in rec["opportunities"]} == set(C.REQUIRED_PRODUCTS)
        assert c.get("/customers/NOPE/optional").status_code == 404
        b = c.get("/business/optional").json()["products"]
        assert set(b) == {"GP05", "GP06"}
        assert b["GP05"]["impact"]["emissions_kg_co2e_per_year"]["customers_with_estimate"] == 0
        assert b["GP05"]["impact"]["emissions_kg_co2e_per_year"]["expected"] is None
        assert b["GP06"]["status_counts"].get("RULED_OUT", 0) > 0
        assert c.get("/business/optional", params={"split": "val"}).status_code == 200
