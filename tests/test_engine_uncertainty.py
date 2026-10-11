"""Uncertainty bands on emissions estimates (engine.recommender.with_range). Run: pytest tests/test_engine_uncertainty.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts.schema import ImpactEstimate  # noqa: E402
from engine import recommender as RE  # noqa: E402


def est(metric="emissions_kg_co2e", value=1000.0, status="OK"):
    return ImpactEstimate(metric=metric, value=value if status == "OK" else None, unit="kg CO2e", status=status,
                          formula="x", inputs={"a": 1})


def test_band_matches_sensitivity_rss():
    s = pd.read_csv(RE.SENSITIVITY_CSV)
    for pid in ("GP01", "GP02", "GP03", "GP04"):
        swing = s.dropna(subset=[f"pct_{pid}"]).groupby("variable")[f"pct_{pid}"].apply(lambda x: x.abs().max())
        assert RE.RANGE_PCT[pid] == pytest.approx(np.sqrt((swing ** 2).sum()) / 100)


def test_range_added_value_unchanged():
    out = RE.with_range("GP01", [est(), est(metric="energy_kwh", value=500.0)])
    r = out[0].inputs["uncertainty_range"]
    assert out[0].value == 1000.0 and r["low"] < 1000.0 < r["high"]
    assert r["plus_minus_pct"] == pytest.approx(RE.RANGE_PCT["GP01"] * 100, abs=0.05)
    assert out[0].inputs["a"] == 1 and "Uncertainty" in out[0].assumptions[-1]
    assert "uncertainty_range" not in out[1].inputs          # energy is not given a carbon band


def test_no_range_for_missing_or_not_applicable():
    for status in ("INSUFFICIENT_DATA", "NOT_APPLICABLE"):
        out = RE.with_range("GP03", [est(status=status)])
        assert out[0].value is None and "uncertainty_range" not in out[0].inputs
