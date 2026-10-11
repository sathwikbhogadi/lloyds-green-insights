"""Customer memory extension (engine/memory.py + API). Run: pytest tests/test_memory.py"""
import copy
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts.schema import EXAMPLE, CustomerRecommendation  # noqa: E402
from engine import memory as M  # noqa: E402

NOW = datetime(2026, 10, 11, 9, 0)


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    return tmp_path / "memory.db"


def make_rec():
    d = copy.deepcopy(EXAMPLE)
    d["opportunities"] += [
        {"opportunity": "GREEN_HOME", "product_id": "GP02", "status": "RULED_OUT", "rule_out_codes": ["NOT_HOME_OWNER"]},
        {"opportunity": "PAPERLESS", "product_id": "GP04", "status": "RECOMMENDED", "propensity": 0.6,
         "confidence": 0.8, "reason_codes": ["PAPER_STATEMENTS"], "action": "Go paperless"},
    ]
    return CustomerRecommendation.model_validate(d)


def frozen(rec):
    """Everything memory must never change, per product."""
    return {o.product_id: (o.status, o.propensity, o.confidence, o.reason_codes, o.rule_out_codes,
                           o.data_quality_codes, [i.model_dump() for i in o.impact]) for o in rec.opportunities}


def test_no_memory_no_change(db):
    rec = make_rec()
    out, changes = M.apply(rec, now=NOW)
    assert out == rec and changes == []


def test_not_now_cools_down_and_moves_last(db):
    rec = make_rec()
    M.record("C10001", "GP01", "not_now", when=NOW - timedelta(days=1))
    out, changes = M.apply(rec, now=NOW)
    ev = next(o for o in out.opportunities if o.product_id == "GP01")
    assert ev.action is None and out.opportunities[-1].product_id == "GP01"
    assert frozen(out) == frozen(rec) and out.memory_applied
    assert any(c.get("change") == "action withheld (cool-down)" for c in changes)


def test_cool_down_expires(db):
    rec = make_rec()
    M.record("C10001", "GP01", "not_now", when=NOW - timedelta(days=31))
    out, _ = M.apply(rec, now=NOW)
    assert next(o for o in out.opportunities if o.product_id == "GP01").action == "Explore EV options"


def test_interested_prioritised(db):
    rec = make_rec()
    M.record("C10001", "GP04", "interested", when=NOW)
    out, changes = M.apply(rec, now=NOW)
    assert out.opportunities[0].product_id == "GP04" and frozen(out) == frozen(rec)
    assert any(c.get("change") == "prioritised" for c in changes)


def test_interest_never_unlocks_a_ruled_out_product(db):
    rec = make_rec()
    M.record("C10001", "GP02", "interested", when=NOW)
    out, _ = M.apply(rec, now=NOW)
    gp02 = next(o for o in out.opportunities if o.product_id == "GP02")
    assert gp02.status.value == "RULED_OUT" and gp02.action is None and out.opportunities[0].product_id != "GP02"


def test_latest_response_wins_and_validation(db):
    M.record("C10001", "GP01", "not_interested", when=NOW - timedelta(days=2))
    M.record("C10001", "GP01", "interested", when=NOW - timedelta(days=1))
    assert M.latest("C10001")["GP01"]["response"] == "interested"
    with pytest.raises(ValueError):
        M.record("C10001", "GP01", "maybe")
    with pytest.raises(ValueError):
        M.record("C10001", "GP09", "interested")


NEEDED = [ROOT / "artifacts" / f for f in ("features.csv", "propensity_scores.csv", "thresholds.json")]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the built artifacts")
def test_api_memory_flow(db):
    import os
    os.environ["GEMINI_API_KEY"] = ""   # never call the real LLM in tests (empty also stops .env re-adding it)
    os.environ["GOOGLE_API_KEY"] = ""
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        before = c.get("/customers/C23268/recommendation").json()
        assert c.post("/customers/c23268/responses", json={"product_id": "GP01", "response": "not_now"}).status_code == 200
        m = c.get("/customers/C23268/memory").json()
        b = {o["product_id"]: o for o in m["before"]}
        a = {o["product_id"]: o for o in m["after"]}
        assert b["GP01"]["action"] and a["GP01"]["action"] is None
        assert all(a[p]["status"] == b[p]["status"] and a[p]["propensity"] == b[p]["propensity"] for p in a)
        after = c.get("/customers/C23268/recommendation").json()
        raw = c.get("/customers/C23268/recommendation", params={"memory": "false"}).json()
        assert after["memory_applied"] and raw["opportunities"] == before["opportunities"]
        assert len(c.get("/customers/C23268/responses").json()["responses"]) == 1
        assert c.get("/responses").json()["responses"][0]["customer_id"] == "C23268"
        assert c.post("/customers/C23268/responses", json={"product_id": "GP01", "response": "maybe"}).status_code == 422
        assert c.post("/customers/NOPE/responses", json={"product_id": "GP01", "response": "interested"}).status_code == 404


def test_reading_never_creates_the_database(db):
    assert M.history("C10001") == [] and M.latest("C10001") == {}
    out, changes = M.apply(make_rec(), now=NOW)
    assert changes == [] and not db.exists()
