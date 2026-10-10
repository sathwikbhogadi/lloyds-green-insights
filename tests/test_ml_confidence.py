"""Tests for the confidence measure (models/confidence.py). Run: pytest tests/test_ml_confidence.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts.reason_codes import DATA_QUALITY_CODES  # noqa: E402
from models import confidence as K  # noqa: E402

FLAGS = ["flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history",
         "flag_missing_demographics", "flag_conflict_ev_fuel"]


def rows(*flag_sets):
    return pd.DataFrame([{f: int(f in fs) for f in FLAGS} for fs in flag_sets])


@pytest.mark.parametrize("product, flags, expected, codes", [
    ("GP01", set(), 1.0, []),
    ("GP01", {"flag_missing_mileage", "flag_missing_pref"}, 0.6, ["MISSING_MILEAGE", "MISSING_SUSTAINABILITY_PREFERENCE"]),
    ("GP01", {"flag_conflict_ev_fuel", "flag_thin_history", "flag_missing_mileage", "flag_missing_pref",
              "flag_missing_demographics"}, 0.0, None),                        # 1.2 of penalties -> clipped at 0
    ("GP02", {"flag_missing_energy"}, 0.6, ["MISSING_ENERGY_DATA"]),
    ("GP03", {"flag_missing_energy", "flag_thin_history"}, 0.3, None),
    ("GP04", {"flag_missing_energy", "flag_missing_mileage"}, 1.0, []),        # not relevant to paperless
    ("GP04", {"flag_thin_history", "flag_missing_demographics"}, 0.6, None),
])
def test_completeness_penalties(product, flags, expected, codes):
    score, got = K.completeness(rows(flags), product)
    assert score[0] == pytest.approx(expected)
    if codes is not None:
        assert got[0] == codes
    assert set(got[0]) <= set(DATA_QUALITY_CODES)


def test_agreement_scales_and_range():
    same = np.full((3, 5), 0.2)
    spread = np.array([[0.05, 0.1, 0.2, 0.3, 0.4]] * 3)
    for scale in ("prob", "logit"):
        a_same, sd_same = K.agreement(same, scale)
        a_spread, _ = K.agreement(spread, scale)
        assert np.allclose(a_same, 1) and np.allclose(sd_same, 0)
        assert ((a_spread >= 0) & (a_spread < 1)).all()
    a, sd = K.agreement(np.array([[0.1, 0.1, 0.1, 0.1, 0.4]]), "prob")
    assert a[0] == pytest.approx(1 - min(1, sd[0] / K.PROB_SD_SCALE))


def test_confidence_is_weighted_mean_in_unit_interval():
    agree, complete = np.array([0.0, 1.0, 0.4]), np.array([1.0, 1.0, 0.2])
    conf = K.combine(agree, complete)
    assert np.allclose(conf, [0.5, 1.0, 0.3])
    assert ((conf >= 0) & (conf <= 1)).all()


def test_bootstraps_are_reproducible():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
    y = (x["a"] + rng.normal(size=400) > 1).astype(int).to_numpy()
    p1 = np.column_stack([m.predict_proba(x)[:, 1] for m in K.train_bootstraps(x, y, 30)])
    p2 = np.column_stack([m.predict_proba(x)[:, 1] for m in K.train_bootstraps(x, y, 30)])
    assert np.array_equal(p1, p2)
    assert not np.allclose(p1[:, 0], p1[:, 1])      # different seeds -> different models
