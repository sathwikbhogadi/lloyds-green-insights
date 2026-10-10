"""
engine.inputs — single entry point for the feature table.

- Validates EXACTLY the 42-column features contract (P1 <-> P2 <-> P3).
- Loads once and caches (path + mtime key); repeated calls are free.
- Precomputes data_timestamps (latest record per source table) so the
  recommender can stamp every CustomerRecommendation without re-reading CSVs.
- NEVER reads data/generated/_private/, labels_takeup.csv or
  scenario_catalog.csv.

Usage:
    frame = load_features()                 # artifacts/features.csv
    facts = frame.facts("C10001")           # dict of the 42 columns
    frame.data_timestamps                   # {"transactions": date(2026,3,30), ...}

Run: python -m engine.inputs       (prints contract check + timestamps)
"""
from __future__ import annotations

import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

# Exact column list, in order (features contract, P1 <-> P2 <-> P3).
FEATURE_COLUMNS: list[str] = [
    "customer_id", "age", "income_band_ord", "home_owner", "region",
    "tenure_months", "months_observed", "sustainability_pref_ord",
    "digital_usage_ord", "spend_fuel_12m", "spend_electricity_12m",
    "spend_gas_12m", "spend_public_transport_12m",
    "spend_home_improvement_12m", "spend_automotive_12m",
    "spend_utilities_12m", "fuel_txn_count_12m", "has_vehicle", "fuel_type",
    "vehicle_age", "annual_mileage", "has_vehicle_loan", "has_mortgage",
    "has_investments", "n_products", "holds_gp01", "holds_gp02", "holds_gp03",
    "elec_kwh_12m", "gas_kwh_12m", "energy_months_observed",
    "paper_statements_last_month", "paper_statements_12m", "digital_txn_mean",
    "branch_visits_mean", "flag_missing_energy", "flag_missing_mileage",
    "flag_missing_pref", "flag_thin_history", "flag_missing_demographics",
    "flag_conflict_ev_fuel", "has_solar_pv",
]

# latest-record date per source table (customers/vehicles are cutoff snapshots)
_TS_SPEC: dict[str, str] = {
    "transactions": "date",
    "energy_usage": "month",
    "digital_usage": "month",
    "products": "start_date",
}
_SNAPSHOT_TABLES = ("customers", "vehicles")


class FeatureFrame:
    """Validated feature table + precomputed metadata. One row per customer."""

    def __init__(self, df: pd.DataFrame,
                 data_timestamps: Optional[dict[str, Optional[date]]] = None,
                 data_cutoff: Optional[date] = None,
                 source: str = "features.csv"):
        validate_features(df)
        self.df = df.reset_index(drop=True)
        self.data_timestamps = data_timestamps or {}
        self.data_cutoff = data_cutoff or C.CUTOFF_DATE
        self.source = source

    def __len__(self) -> int:
        return len(self.df)

    @property
    def customer_ids(self) -> list[str]:
        return self.df["customer_id"].tolist()

    def facts(self, customer_id: str) -> dict[str, Any]:
        """The 42-column facts dict for one customer (NaN kept as NaN)."""
        row = self.df.loc[self.df["customer_id"] == customer_id]
        if row.empty:
            raise KeyError(f"customer_id '{customer_id}' not in feature table "
                           f"({len(self)} rows)")
        return row.iloc[0].to_dict()

    def iter_facts(self) -> Iterator[tuple[str, dict[str, Any]]]:
        for rec in self.df.to_dict(orient="records"):
            yield rec["customer_id"], rec


def validate_features(df: pd.DataFrame) -> None:
    """Exact 42-column contract. Raises ValueError with a precise message."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in FEATURE_COLUMNS]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing columns: {missing}")
        if extra:
            parts.append(f"unexpected columns: {extra}")
        parts.append(f"expected exactly {len(FEATURE_COLUMNS)} columns "
                     f"in the agreed order")
        raise ValueError("features contract violated — " + "; ".join(parts))
    if list(df.columns) != FEATURE_COLUMNS:
        # present but wrong order -> fix silently is dangerous; demand order
        raise ValueError(
            "features contract violated — columns present but not in the "
            "agreed order. Reorder to FEATURE_COLUMNS order.")
    if df["customer_id"].duplicated().any():
        dups = df.loc[df["customer_id"].duplicated(), "customer_id"].head(5).tolist()
        raise ValueError(f"customer_id not unique (e.g. {dups})")
    if len(df) == 0:
        raise ValueError("feature table is empty")


def compute_data_timestamps(data_dir: Path | str | None = None
                            ) -> dict[str, Optional[date]]:
    """Latest record date per source table (<= cutoff). None when absent."""
    d = Path(data_dir) if data_dir else C.GENERATED_DIR
    out: dict[str, Optional[date]] = {}
    for table, col in _TS_SPEC.items():
        path = d / f"{table}.csv"
        out[table] = None
        if not path.exists():
            continue
        try:
            s = pd.read_csv(path, usecols=[col], dtype=str)[col]
        except (ValueError, OSError):
            continue
        s = pd.to_datetime(s, errors="coerce").dropna()
        s = s[s.dt.date <= C.CUTOFF_DATE]
        out[table] = s.max().date() if len(s) else None
    for table in _SNAPSHOT_TABLES:
        out[table] = C.CUTOFF_DATE if (d / f"{table}.csv").exists() else None
    return out


# ----------------------------------------------------------------------
# load-once cache
# ----------------------------------------------------------------------
_CACHE: dict[tuple[str, float], FeatureFrame] = {}


def clear_cache() -> None:
    _CACHE.clear()


def load_features(path: Path | str | None = None,
                  data_dir: Path | str | None = None,
                  use_cache: bool = True) -> FeatureFrame:
    """Load + validate the feature table. Cached by (resolved path, mtime).

    path default: <ROOT>/artifacts/features.csv (P1's pipeline.features output).
    """
    p = Path(path) if path else C.ROOT / "artifacts" / "features.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"feature table not found: {p}\n"
            f"Produce it with `python -m pipeline.features` (P1) or "
            f"`python -m models.features_standin` (P2), or use "
            f"engine.standins.build_frame() as a last-resort dev fallback.")
    p = p.resolve()
    mtime = p.stat().st_mtime
    key = (str(p), mtime)
    if use_cache and key in _CACHE:
        return _CACHE[key]
    df = pd.read_csv(p)
    frame = FeatureFrame(
        df,
        data_timestamps=compute_data_timestamps(data_dir),
        data_cutoff=C.CUTOFF_DATE,
        source=str(p),
    )
    if use_cache:
        _CACHE[key] = frame
    return frame


def postcode_area(postcode: Any) -> Optional[str]:
    """Leading letters of a UK postcode ('M14'->'M', 'SW1'->'SW')."""
    if postcode is None or (isinstance(postcode, float) and pd.isna(postcode)):
        return None
    m = re.match(r"^[A-Z]+", str(postcode).strip().upper())
    return m.group(0) if m else None


def main() -> None:
    try:
        frame = load_features()
    except FileNotFoundError as e:
        print(e)
        print("\nFalling back to engine.standins ...")
        from engine.standins import build_frame
        frame = build_frame()
    print(f"Feature table OK: {len(frame)} customers, source={frame.source}")
    print(f"Columns: {len(FEATURE_COLUMNS)} (contract exact)")
    print("data_timestamps:")
    for t, ts in frame.data_timestamps.items():
        print(f"  {t:16s} {ts}")
    print(f"data_cutoff      {frame.data_cutoff}")
    missing_pct = frame.df.isna().mean().mul(100).round(1)
    top = missing_pct.sort_values(ascending=False).head(8)
    print("Top missing %:")
    for col, pct in top.items():
        print(f"  {col:28s} {pct}%")


if __name__ == "__main__":
    main()
