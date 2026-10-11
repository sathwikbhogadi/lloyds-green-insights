"""Optional schemes must work in business pickers without changing core totals."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main as api


@pytest.fixture
def client(monkeypatch):
    core = pd.DataFrame([
        dict(customer_id=cid, product_id="GP01", region=region, age=age,
             income_band_ord=2, status="RECOMMENDED", split=split,
             propensity=.8, confidence=.9, needs_human_review=0,
             emissions_kg_co2e=100, emissions_status="OK")
        for cid, region, age, split in [("A", "North", 30, "val"),
            ("B", "South", 60, "train"), ("C", "North", 45, "val")]])
    optional = pd.DataFrame([
        dict(customer_id=cid, product_id=pid, status="RECOMMENDED", split=split,
             propensity=p, confidence=.9, emissions_kg_co2e=impact,
             emissions_status="INSUFFICIENT_DATA" if impact is None else "OK",
             result_json=json.dumps({"needs_human_review": review}))
        for pid in ["GP05", "GP06"]
        for cid, p, split, impact, review in [
            ("A", .9, "val", None if pid == "GP05" else 100, False),
            ("B", .7, "train", None if pid == "GP05" else 300, False),
            ("C", .99, "val", None if pid == "GP05" else 500, True)]])
    monkeypatch.setattr(api, "_opportunities", lambda: core)
    monkeypatch.setattr(api, "_optional", lambda: optional)
    return TestClient(api.app)


@pytest.mark.parametrize("product", ["GP05", "GP06"])
def test_contacts_optional_filters_and_ranking(client, product):
    response = client.get("/business/contacts", params={"product": product})
    assert response.status_code == 200
    assert [r["customer_id"] for r in response.json()["contacts"]] == ["A", "B"]
    filtered = client.get("/business/contacts", params={"product": product, "split": "val"}).json()
    assert [r["customer_id"] for r in filtered["contacts"]] == ["A"]
    ranked = client.get("/business/contacts", params={"product": product, "sort": "impact"}).json()
    if product == "GP05":
        assert all(r["expected_kg_co2e_per_year"] is None for r in ranked["contacts"])
    else:
        assert [r["customer_id"] for r in ranked["contacts"]] == ["B", "A"]
        assert ranked["contacts"][0]["expected_kg_co2e_per_year"] == 210


@pytest.mark.parametrize("by", ["region", "age_band", "income_band"])
@pytest.mark.parametrize("product", ["GP05", "GP06"])
def test_optional_segments_preserve_missing_impact(client, product, by):
    response = client.get("/business/segments", params={"product": product, "by": by, "split": "val"})
    assert response.status_code == 200
    rows = response.json()["top_segments"]
    assert sum(r["eligible"] for r in rows) == 2
    if product == "GP05":
        assert all(r["expected_kg_co2e_per_year"] is None for r in rows)
    else:
        assert sum(r["expected_kg_co2e_per_year"] for r in rows) == 585


def test_core_ranking_unchanged_and_unknown_product_rejected(client):
    response = client.get("/business/contacts", params={"product": "GP01"})
    assert response.status_code == 200
    assert response.json()["contacts"][0]["expected_kg_co2e_per_year"] == 80
    assert client.get("/business/contacts", params={"product": "GP07"}).status_code == 422
