"""
tests/test_engine_inputs.py — feature-contract validation + caching.

The engine's front door: exactly 42 columns in the agreed order, unique
customer ids, load-once caching, and data_timestamps that never exceed the
cutoff. Never touches data/generated/_private/.
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from engine.inputs import (  # noqa: E402
    FEATURE_COLUMNS, FeatureFrame, clear_cache, compute_data_timestamps,
    load_features, postcode_area, validate_features,
)


def mini_df(n: int = 3) -> pd.DataFrame:
    df = pd.DataFrame({c: [0] * n for c in FEATURE_COLUMNS})
    df["customer_id"] = [f"C{i}" for i in range(n)]
    return df


class TestValidation:
    def test_accepts_exact_contract(self):
        validate_features(mini_df())

    def test_rejects_missing_column(self):
        df = mini_df().drop(columns=["has_solar_pv"])
        with pytest.raises(ValueError, match="missing columns"):
            validate_features(df)

    def test_rejects_extra_column(self):
        df = mini_df()
        df["secret_feature"] = 1
        with pytest.raises(ValueError, match="unexpected columns"):
            validate_features(df)

    def test_rejects_wrong_order(self):
        cols = list(FEATURE_COLUMNS)
        cols[0], cols[1] = cols[1], cols[0]
        df = mini_df()[cols]
        with pytest.raises(ValueError, match="not in the agreed order"):
            validate_features(df)

    def test_rejects_duplicate_customer_id(self):
        df = mini_df(2)
        df.loc[1, "customer_id"] = df.loc[0, "customer_id"]
        with pytest.raises(ValueError, match="not unique"):
            validate_features(df)

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="empty"):
            validate_features(mini_df(0))

    def test_column_count_is_42(self):
        assert len(FEATURE_COLUMNS) == 42
        assert FEATURE_COLUMNS[0] == "customer_id"
        assert FEATURE_COLUMNS[-1] == "has_solar_pv"

    def test_featureframe_stores_metadata(self):
        ts = {"transactions": date(2026, 3, 30)}
        fr = FeatureFrame(mini_df(), data_timestamps=ts,
                          data_cutoff=C.CUTOFF_DATE)
        assert len(fr) == 3
        assert fr.customer_ids == ["C0", "C1", "C2"]
        assert fr.data_timestamps == ts
        assert fr.data_cutoff == C.CUTOFF_DATE

    def test_facts_lookup(self):
        fr = FeatureFrame(mini_df())
        f = fr.facts("C1")
        assert f["customer_id"] == "C1"
        assert len(f) == 42
        with pytest.raises(KeyError):
            fr.facts("NOPE")

    def test_iter_facts_covers_all(self):
        fr = FeatureFrame(mini_df(5))
        assert len(list(fr.iter_facts())) == 5


class TestTimestamps:
    def test_compute_from_generated_dir(self):
        ts = compute_data_timestamps(C.GENERATED_DIR)
        assert set(ts) == {"transactions", "energy_usage", "digital_usage",
                           "products", "customers", "vehicles"}
        for table, d in ts.items():
            if d is not None:
                assert d <= C.CUTOFF_DATE, f"{table} timestamp past cutoff"

    def test_missing_dir_yields_nones(self, tmp_path):
        ts = compute_data_timestamps(tmp_path)
        assert all(v is None for v in ts.values())


class TestCacheAndLoading:
    def setup_method(self):
        clear_cache()

    def test_load_features_missing_file_message(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="feature table not found"):
            load_features(tmp_path / "nope.csv")

    def test_load_and_cache(self, tmp_path):
        p = tmp_path / "features.csv"
        mini_df(4).to_csv(p, index=False)
        f1 = load_features(p, data_dir=C.GENERATED_DIR)
        f2 = load_features(p, data_dir=C.GENERATED_DIR)
        assert f1 is f2  # same cached object
        assert len(f1) == 4

    def test_cache_busted_on_rewrite(self, tmp_path):
        p = tmp_path / "features.csv"
        mini_df(4).to_csv(p, index=False)
        f1 = load_features(p)
        mini_df(6).to_csv(p, index=False)
        f2 = load_features(p)  # mtime differs -> reload
        assert len(f2) == 6

    def test_cache_disabled(self, tmp_path):
        p = tmp_path / "features.csv"
        mini_df(4).to_csv(p, index=False)
        f1 = load_features(p, use_cache=False)
        f2 = load_features(p, use_cache=False)
        assert f1 is not f2
        assert len(f1) == len(f2)


class TestHelpers:
    def test_postcode_area(self):
        assert postcode_area("M14") == "M"
        assert postcode_area("sw1a") == "SW"
        assert postcode_area("EX28") == "EX"
        assert postcode_area(None) is None
        assert postcode_area(float("nan")) is None

    def test_private_dir_never_in_source(self):
        # the loader only ever points at artifacts/ + data tables
        import engine.inputs as mod
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "_private" in src  # only as an explicit NEVER-read note
        assert src.count("_private") <= 2  # docstring + comment only


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
