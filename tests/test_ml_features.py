"""Tests for the features stand-in (models/features_standin.py). Run: pytest tests/test_ml_features.py"""
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import features_standin as F  # noqa: E402


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic.py"), "--n", "300", "--out", str(out)],
                   check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def feats(tiny_data):
    return F.build(tiny_data, "true")


def test_columns_and_rows(feats, tiny_data):
    assert list(feats.columns) == F.COLUMNS
    assert feats["customer_id"].is_unique
    assert len(feats) == len(pd.read_csv(tiny_data / "customers.csv"))


def test_columns_match_spec_document():
    spec = (ROOT / "models" / "features_spec.md").read_text(encoding="utf-8")
    rows = [line.split("|")[1].strip() for line in spec.splitlines()
            if line.startswith("| ") and not line.startswith("| column") and line.count("|") >= 4]
    assert rows == F.COLUMNS


def test_splits_are_disjoint_and_complete(tiny_data):
    s = pd.read_csv(tiny_data / "splits.csv")
    assert s["customer_id"].is_unique
    assert set(s["split"]) == {"train", "val", "test"}


def test_future_rows_are_ignored(tiny_data, feats, tmp_path):
    data = tmp_path / "future"
    shutil.copytree(tiny_data, data, ignore=shutil.ignore_patterns("_private"))
    cid = feats["customer_id"].iloc[0]
    tx = pd.read_csv(data / "transactions.csv")
    tx.loc[len(tx)] = ["TFUTURE1", cid, "2026-06-15", "SHELL 1234", 9999.0, "D"]
    tx.to_csv(data / "transactions.csv", index=False)
    lab = pd.read_csv(data / "labels_transaction_category.csv")
    lab.loc[len(lab)] = ["TFUTURE1", "Fuel"]
    lab.to_csv(data / "labels_transaction_category.csv", index=False)
    en = pd.read_csv(data / "energy_usage.csv")
    en.loc[len(en)] = [cid, "2026-05-01", 99999.0, 99999.0]
    en.to_csv(data / "energy_usage.csv", index=False)
    pr = pd.read_csv(data / "products.csv")
    pr.loc[len(pr)] = [cid, "GP01_EV_FINANCE", "2026-05-01", 1.0, "active"]
    pr.to_csv(data / "products.csv", index=False)

    after = F.build(data, "true")
    before_row = feats.set_index("customer_id").loc[cid]
    after_row = after.set_index("customer_id").loc[cid]
    for col in ("spend_fuel_12m", "elec_kwh_12m", "holds_gp01", "n_products"):
        assert before_row[col] == pytest.approx(after_row[col], nan_ok=True), col


def test_missing_values_and_flags(feats):
    assert feats.loc[feats["flag_missing_energy"] == 1, "elec_kwh_12m"].isna().all()
    no_vehicle = feats["has_vehicle"] == 0
    assert (feats.loc[no_vehicle, "fuel_type"] == "none").all()
    assert (feats.loc[no_vehicle, "flag_missing_mileage"] == 0).all()
    ev_conflict = feats["flag_conflict_ev_fuel"] == 1
    assert (feats.loc[ev_conflict, "fuel_type"] == "electric").all()
    assert feats["months_observed"].between(1, 12).all()
    assert (feats[[c for c in F.COLUMNS if c.startswith("spend_")]] >= 0).all().all()
