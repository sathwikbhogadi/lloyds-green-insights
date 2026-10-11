"""Tests for the HTTP API (api/main.py). Needs the built artifacts; skipped otherwise.
Run: pytest tests/test_api.py"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NEEDED = [ROOT / "artifacts" / f for f in ("features.csv", "propensity_scores.csv", "thresholds.json")]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED) or not (ROOT / "data" / "generated" / "splits.csv").exists(),
                                reason="needs data/generated and the artifacts from the rebuild")

from fastapi.testclient import TestClient  # noqa: E402

from contracts.schema import CustomerRecommendation  # noqa: E402


@pytest.fixture(scope="module")
def client():
    import os
    os.environ["GEMINI_API_KEY"] = ""   # never call the real LLM in tests (empty also stops .env re-adding it)
    os.environ["GOOGLE_API_KEY"] = ""
    from api.main import app
    with TestClient(app) as c:                   # runs the start-up warm-up
        yield c


def test_health_ready(client):
    h = client.get("/health").json()
    assert h["status"] == "ok", h
    assert h["data_cutoff"] == "2026-03-31"
    assert set(h["model_versions"]) == {"GP01", "GP02", "GP03", "GP04"}


def test_recommendation_matches_contract(client):
    cid = client.get("/customers", params={"split": "val", "limit": 1}).json()["customers"][0]["customer_id"]
    r = client.get(f"/customers/{cid}/recommendation")
    assert r.status_code == 200
    rec = CustomerRecommendation.model_validate(r.json())
    assert rec.customer_id == cid and len(rec.opportunities) == 4


def test_insights_template_path(client):
    r = client.get("/customers/C10001/insights", params={"use_llm": "false"})
    assert r.status_code == 200
    body = r.json()
    assert body["insight"]["path"] == "template"
    assert "recommendation" in body and body["recommendation"]["customer_id"] == "C10001"


def test_insights_without_key_falls_back_to_template(client):
    body = client.get("/customers/C10001/insights").json()
    assert body["insight"]["path"] == "template"     # no key in tests -> grounded template, never an error


def test_unknown_customer_is_404(client):
    assert client.get("/customers/NOPE/recommendation").status_code == 404
    assert client.get("/customers/NOPE/insights").status_code == 404


def test_scenarios(client):
    sc = client.get("/scenarios").json()
    assert "CONFLICT_EV_WITH_FUEL_SPEND" in sc and sc["CONFLICT_EV_WITH_FUEL_SPEND"]["count"] > 0
    one = client.get("/scenarios/RULED_OUT_EV_OWNER", params={"limit": 3}).json()
    assert len(one["customers"]) == 3
    assert client.get("/scenarios/NOT_A_SCENARIO").status_code == 404


def test_customers_paging_and_validation(client):
    page = client.get("/customers", params={"split": "test", "limit": 5, "offset": 10}).json()
    assert page["total"] == 3000 and len(page["customers"]) == 5
    assert client.get("/customers", params={"split": "bogus"}).status_code == 422


HAS_C360 = (ROOT / "artifacts" / "customer360.csv").exists()
HAS_DB = (ROOT / "artifacts" / "results.db").exists()


@pytest.mark.skipif(not HAS_C360, reason="needs artifacts/customer360.csv (python -m pipeline.customer360)")
def test_profile_customer360(client):
    r = client.get("/customers/C10001/profile")
    assert r.status_code == 200
    p = r.json()
    for section in ("identity", "demographics", "vehicle", "products", "spend_12m_gbp", "energy", "digital",
                    "data_quality_flags", "data_timestamps"):
        assert section in p, section
    assert isinstance(p["products"]["active_products"], list)
    assert client.get("/customers/NOPE/profile").status_code == 404


@pytest.mark.skipif(not HAS_DB, reason="needs artifacts/results.db (python -m engine.recommender)")
def test_business_summary_is_consistent(client):
    s = client.get("/business/summary").json()
    assert s["customers_analysed"] == 20000 and s["opportunities_analysed"] == 80000
    prods = s["products"]
    assert set(prods) == {"GP01", "GP02", "GP03", "GP04"}
    assert sum(p["recommended"] for p in prods.values()) == s["recommended_total"]
    em = [p["impact"]["emissions_kg_co2e_per_year"] for p in prods.values()]
    assert s["impact_totals_per_year"]["emissions_kg_co2e"]["expected"] == pytest.approx(sum(e["expected"] for e in em), abs=1)
    for e in em:
        assert 0 <= e["expected"] <= e["max_potential"]
    assert isinstance(s["impact_totals_per_year"]["energy_kwh"], str)        # deliberately not summed
    assert "not a carbon reduction" in prods["GP04"]["impact"]["digital_adoption_accounts"]["note"]
    assert "estimate" in s["impact_label"]
    val = client.get("/business/summary", params={"split": "val"}).json()
    assert val["customers_analysed"] == 3000


@pytest.mark.skipif(not HAS_DB, reason="needs artifacts/results.db (python -m engine.recommender)")
def test_business_segments(client):
    g = client.get("/business/segments", params={"product": "GP03", "by": "region", "top": 5}).json()
    vals = [r["expected_kg_co2e_per_year"] for r in g["top_segments"]]
    assert len(vals) == 5 and vals == sorted(vals, reverse=True)
    for by in ("age_band", "income_band"):
        assert client.get("/business/segments", params={"product": "GP01", "by": by}).status_code == 200
    assert client.get("/business/segments", params={"product": "GP09"}).status_code == 422
    assert client.get("/business/segments", params={"product": "GP01", "by": "postcode"}).status_code == 422


def test_customer_ids_are_case_insensitive(client):
    assert client.get("/customers/c10001/recommendation").status_code == 200
    body = client.get("/customers/ c10001 /insights", params={"use_llm": "false"}).json()
    assert body["customer_id"] == "C10001"
    if HAS_C360:
        assert client.get("/customers/c10001/profile").status_code == 200


@pytest.mark.skipif(not HAS_DB, reason="needs artifacts/results.db (python -m engine.recommender)")
def test_business_outcomes_and_contacts(client):
    s = client.get("/business/summary").json()
    for pid, b in s["products"].items():
        assert 0 <= b["expected_take_ups"] <= b["recommended"], pid
    c = client.get("/business/contacts", params={"product": "GP01", "limit": 10}).json()
    props = [r["propensity"] for r in c["contacts"]]
    assert len(props) == 10 and props == sorted(props, reverse=True)
    imp = client.get("/business/contacts", params={"product": "GP03", "sort": "impact", "limit": 5}).json()
    vals = [r["expected_kg_co2e_per_year"] for r in imp["contacts"]]
    assert vals == sorted(vals, reverse=True)
    # never contact review-flagged customers
    review = {r["customer_id"] for r in client.get("/scenarios/CONFLICT_EV_WITH_FUEL_SPEND", params={"limit": 200}).json()["customers"]}
    allc = client.get("/business/contacts", params={"product": "GP01", "limit": 500}).json()["contacts"]
    assert not review & {r["customer_id"] for r in allc}
    assert client.get("/business/contacts", params={"product": "GP09"}).status_code == 422
