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
    os.environ.pop("GEMINI_API_KEY", None)        # never call the real LLM in tests
    os.environ.pop("GOOGLE_API_KEY", None)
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
