"""Tests for the propensity models (models/propensity.py). Run: pytest tests/test_ml_propensity.py"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts.reason_codes import DATA_QUALITY_CODES, REASON_CODES  # noqa: E402
from models import features_standin as F  # noqa: E402
from models import propensity as P  # noqa: E402


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """1,000-customer dataset + features, with all propensity outputs redirected to a temp folder."""
    tmp = tmp_path_factory.mktemp("prop")
    data = tmp / "data"
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic.py"), "--n", "1000", "--out", str(data)],
                   check=True, capture_output=True)
    feats = tmp / "features.csv"
    F.build(data, "true").to_csv(feats, index=False)
    P.MODEL_DIR, P.FIG_DIR, P.SCORES_CSV = tmp / "models", tmp / "figures", tmp / "propensity_scores.csv"
    P.FIG_DIR.mkdir()
    return data, feats


@pytest.fixture(scope="module")
def gp04(small):
    data, feats = small
    return P.run_product("GP04", data, feats)


def test_no_forbidden_features():
    for product, cols in P.FEATURES.items():
        assert not set(cols) & P.FORBIDDEN, product


def test_scores_cover_all_customers_and_are_probabilities(gp04, small):
    s = gp04["_scored"]
    n_customers = len(pd.read_csv(small[0] / "customers.csv"))
    assert len(s) == n_customers and s["customer_id"].is_unique
    assert s["propensity"].between(0, 1).all() and s["propensity_uncalibrated"].between(0, 1).all()
    assert s["confidence"].between(0, 1).all()


def test_fitted_on_train_only(gp04, small):
    data, _ = small
    lab = pd.read_csv(data / "labels_takeup.csv")
    spl = pd.read_csv(data / "splits.csv")
    lab = lab[(lab["product_id"] == "GP04") & lab["applicable"]].merge(spl, on="customer_id")
    n_train = int((lab["split"] == "train").sum())
    art = joblib.load(P.MODEL_DIR / "GP04_lgbm.joblib")
    assert art["n_train_rows"] == n_train == gp04["n_train"]
    assert art["calibrator"].n_train_rows_ == n_train          # calibrated on OOF train predictions
    assert joblib.load(P.MODEL_DIR / "GP04_rule.joblib")["model"].n_train_rows_ == n_train


def test_same_seed_same_scores(gp04, small):
    again = P.run_product("GP04", *small)["_scored"]
    pd.testing.assert_frame_equal(gp04["_scored"], again)


def test_metrics_are_sane(gp04):
    v = gp04["val"]
    assert v["prevalence"]["roc_auc"] == pytest.approx(0.5)
    assert 0.5 < v["lgbm"]["roc_auc"] < 0.99
    assert v["lgbm"]["roc_auc_ci"][0] <= v["lgbm"]["roc_auc"] <= v["lgbm"]["roc_auc_ci"][1]


def test_list_columns_are_json_and_never_nan(gp04):
    P.write_scores(gp04["_scored"], ["GP04"])
    s = pd.read_csv(P.SCORES_CSV)                       # plain read, no special options
    registries = {"reason_codes": REASON_CODES, "data_quality_codes": DATA_QUALITY_CODES, "evidence_json": None}
    for col, registry in registries.items():
        assert s[col].notna().all(), f"{col} has NaN"
        parsed = s[col].map(json.loads)
        assert parsed.map(lambda v: isinstance(v, list)).all(), col
        if registry is not None:
            assert {c for codes in parsed for c in codes} <= set(registry), col


def test_missing_feature_column_gives_clear_error(small, tmp_path):
    """Adapted from Teja's version: a features file without a required column fails with a clear message."""
    data, feats = small
    bad = tmp_path / "features_missing.csv"
    pd.read_csv(feats).drop(columns=["annual_mileage"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match=r"Missing columns in features.*annual_mileage"):
        P.load(data, bad, "GP01")
    P.load(data, bad, "GP04")          # GP04 does not use annual_mileage, so it still loads
