"""
engine.standins — LAST-RESORT feature builder for engine development.

Priority order for the engine:
  1. artifacts/features.csv        (P1 pipeline.features)      <- production
  2. models.features_standin.py    (P2)                        <- development
  3. engine.standins.build_frame() (this file)                 <- fallback

This module computes ONLY the columns the rules gate + carbon engine actually
consume, straight from the raw generated tables. Other contract columns are
present but NaN (honest gaps, never guesses). It exists so P3 can develop and
demo end-to-end before P1/P2 artifacts land. Switching to production features
is a one-line change: engine.inputs.load_features().

NEVER reads data/generated/_private/, labels_takeup.csv or
scenario_catalog.csv. Fuel spend uses a crude merchant keyword match (no
label leakage); P1's predicted categories replace it later.

Run: python -m engine.standins       (builds the frame and prints a summary)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from engine.inputs import (  # noqa: E402
    FEATURE_COLUMNS, FeatureFrame, compute_data_timestamps, postcode_area,
)

INCOME_MAP = {"<20k": 0, "20-35k": 1, "35-50k": 2, "50-75k": 3,
              "75-100k": 4, "100k+": 5}
PREF_MAP = {"low": 0, "medium": 1, "high": 2}
FUEL_KEYWORDS = ("petrol", "diesel", "fuel", "shell", "esso", "bp ",
                 "texaco", "jet ", "murco", "circle k")


def _annualise(total: float, months: int) -> float:
    if months <= 0:
        return float("nan")
    return total / months * 12.0


def _months_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Whole calendar months from start's month to end's month, inclusive."""
    return (end.year - start.year) * 12 + (end.month - start.month) + 1


def build_frame(data_dir: Path | str | None = None,
                verbose: bool = False) -> FeatureFrame:
    d = Path(data_dir) if data_dir else C.GENERATED_DIR
    cutoff = pd.Timestamp(C.CUTOFF_DATE)
    hist_start = pd.Timestamp(C.HISTORY_START)

    notes: list[str] = []

    # ---------- customers ----------
    cust = pd.read_csv(d / "customers.csv")
    cust["home_owner"] = (cust["home_owner"].astype(str).str.lower()
                          .isin(["true", "1", "yes"])).astype(int)
    cust["age"] = pd.to_numeric(cust["age"], errors="coerce")
    cust["income_band_ord"] = (cust["income_band"].map(INCOME_MAP)
                               .astype("float"))
    cust["sustainability_pref_ord"] = (cust["sustainability_preference"]
                                       .map(PREF_MAP).astype("float"))
    cust["digital_usage_ord"] = (cust["digital_usage"].map(PREF_MAP)
                                 .fillna(0).astype(int))
    cust["region"] = cust["postcode"].map(postcode_area)
    preg = pd.read_csv(d / "postcode_regions.csv")
    cust["region"] = (cust["region"]
                      .map(dict(zip(preg["postcode_area"], preg["region"]))))
    if "has_solar_pv" in cust.columns:
        cust["has_solar_pv"] = (pd.to_numeric(cust["has_solar_pv"],
                                              errors="coerce")
                                .fillna(0).astype(int))
    else:
        cust["has_solar_pv"] = 0
        notes.append("customers.has_solar_pv column missing (generator not "
                     "regenerated yet) — standin assumes 0 for everyone.")
    since = pd.to_datetime(cust["customer_since"], errors="coerce")
    cust["tenure_months"] = ((cutoff.year - since.dt.year) * 12
                             + (cutoff.month - since.dt.month)).astype(int)
    obs_start = since.fillna(hist_start).clip(lower=hist_start)
    cust["months_observed"] = _months_frame(obs_start, cutoff).clip(1, 12)
    cust["flag_missing_pref"] = cust["sustainability_pref_ord"].isna().astype(int)
    cust["flag_missing_demographics"] = (
        cust["age"].isna() | cust["income_band_ord"].isna()).astype(int)
    cust["flag_thin_history"] = (cust["months_observed"] <= 3).astype(int)

    # ---------- vehicles ----------
    veh_path = d / "vehicles.csv"
    if veh_path.exists():
        veh = pd.read_csv(veh_path).drop_duplicates("customer_id")
        veh["has_vehicle"] = 1
        veh["annual_mileage"] = pd.to_numeric(veh["annual_mileage"],
                                              errors="coerce")
        veh["vehicle_age"] = pd.to_numeric(veh["vehicle_age"], errors="coerce")
        veh_cols = veh[["customer_id", "has_vehicle", "fuel_type",
                        "vehicle_age", "annual_mileage"]]
    else:
        veh_cols = pd.DataFrame(columns=["customer_id", "has_vehicle",
                                         "fuel_type", "vehicle_age",
                                         "annual_mileage"])
    df = cust.merge(veh_cols, on="customer_id", how="left")
    df["has_vehicle"] = df["has_vehicle"].fillna(0).astype(int)
    df["fuel_type"] = df["fuel_type"].fillna("none")
    df["flag_missing_mileage"] = (
        (df["has_vehicle"] == 1) & df["annual_mileage"].isna()).astype(int)

    # ---------- products ----------
    prod = pd.read_csv(d / "products.csv")
    prod["start_date"] = pd.to_datetime(prod["start_date"], errors="coerce")
    active = prod[(prod["status"] == "active")
                  & (prod["start_date"] <= cutoff)].copy()
    active["product"] = active["product"].astype(str)
    g = active.groupby("customer_id")["product"]
    prod_df = pd.DataFrame({
        "n_products": g.size(),
        "holds_gp01": g.apply(lambda s: int(s.str.startswith("GP01").any())),
        "holds_gp02": g.apply(lambda s: int(s.str.startswith("GP02").any())),
        "holds_gp03": g.apply(lambda s: int(s.str.startswith("GP03").any())),
        "has_vehicle_loan": g.apply(lambda s: int((s == "VEHICLE_LOAN").any())),
        "has_mortgage": g.apply(lambda s: int((s == "MORTGAGE").any())),
        "has_investments": g.apply(lambda s: int((s == "INVESTMENTS").any())),
    }).reset_index()
    df = df.merge(prod_df, on="customer_id", how="left")
    for col in ("n_products", "holds_gp01", "holds_gp02", "holds_gp03",
                "has_vehicle_loan", "has_mortgage", "has_investments"):
        df[col] = df[col].fillna(0).astype(int)

    # ---------- energy_usage ----------
    en = pd.read_csv(d / "energy_usage.csv")
    en["month"] = pd.to_datetime(en["month"], errors="coerce")
    en = en[en["month"] <= cutoff]
    eg = en.groupby("customer_id")
    energy = pd.DataFrame({
        "elec_total": eg["electricity_kwh"].sum(min_count=1),
        "gas_total": eg["gas_kwh"].sum(min_count=1),
        "energy_months_observed": eg.size(),
    }).reset_index()
    df = df.merge(energy, on="customer_id", how="left")
    df["energy_months_observed"] = (df["energy_months_observed"]
                                    .fillna(0).astype(int))
    m = df["energy_months_observed"]
    df["elec_kwh_12m"] = [ _annualise(t, n) if n > 0 else float("nan")
                           for t, n in zip(df["elec_total"], m) ]
    df["gas_kwh_12m"] = [ _annualise(t, n) if n > 0 else float("nan")
                          for t, n in zip(df["gas_total"], m) ]
    df = df.drop(columns=["elec_total", "gas_total"])
    df["flag_missing_energy"] = (df["energy_months_observed"] == 0).astype(int)

    # ---------- digital_usage ----------
    du = pd.read_csv(d / "digital_usage.csv")
    du["month"] = pd.to_datetime(du["month"], errors="coerce")
    du = du[du["month"] <= cutoff]
    dg = du.groupby("customer_id")
    dig = pd.DataFrame({
        "paper_sum": dg["paper_statements"].sum(min_count=1),
        "dig_months": dg.size(),
        "digital_txn_mean": dg["digital_transactions"].mean(),
        "branch_visits_mean": dg["branch_visits"].mean(),
    }).reset_index()
    last = (du.sort_values("month").groupby("customer_id").tail(1)
            [["customer_id", "paper_statements"]]
            .rename(columns={"paper_statements": "paper_statements_last_month"}))
    dig = dig.merge(last, on="customer_id", how="left")
    df = df.merge(dig, on="customer_id", how="left")
    df["paper_statements_12m"] = [
        _annualise(s, n) if n > 0 else float("nan")
        for s, n in zip(df["paper_sum"], df["dig_months"]) ]
    df = df.drop(columns=["paper_sum", "dig_months"])

    # ---------- crude fuel spend (keyword match; P1 categories replace later) ---
    txn = pd.read_csv(d / "transactions.csv",
                      usecols=["customer_id", "date", "merchant_description",
                               "amount", "debit_credit"])
    txn["date"] = pd.to_datetime(txn["date"], errors="coerce")
    txn = txn[txn["date"] <= cutoff]
    desc = txn["merchant_description"].fillna("").str.lower()
    is_fuel = desc.apply(lambda s: any(k in s for k in FUEL_KEYWORDS))
    ft = txn[is_fuel].copy()
    ft["signed"] = np.where(ft["debit_credit"].str.upper() == "D",
                            ft["amount"], -ft["amount"])
    fg = ft.groupby("customer_id")
    debits = ft[ft["debit_credit"].str.upper() == "D"].groupby("customer_id").size()
    fuel = pd.DataFrame({
        "fuel_net": fg["signed"].sum(min_count=1),
        "fuel_debits": debits,
    }).reset_index()
    df = df.merge(fuel, on="customer_id", how="left")
    df["spend_fuel_12m"] = [
        max(_annualise(n, o), 0.0) if not pd.isna(n) else 0.0
        for n, o in zip(df["fuel_net"], df["months_observed"]) ]
    df["fuel_txn_count_12m"] = [
        _annualise(c, o) if not pd.isna(c) else 0.0
        for c, o in zip(df["fuel_debits"], df["months_observed"]) ]
    df = df.drop(columns=["fuel_net", "fuel_debits"])
    df["flag_conflict_ev_fuel"] = (
        (df["fuel_type"] == "electric")
        & (df["spend_fuel_12m"] >= 50)).astype(int)
    notes.append("spend_fuel_12m uses a crude merchant keyword match "
                 "(standin); P1's predicted categories replace it.")

    # ---------- remaining contract columns: honest NaN ----------
    for col in ("spend_electricity_12m", "spend_gas_12m",
                "spend_public_transport_12m", "spend_home_improvement_12m",
                "spend_automotive_12m", "spend_utilities_12m"):
        df[col] = float("nan")
    notes.append("Non-fuel spend_* columns are NaN under the standin "
                 "(they are not consumed by the rules gate or carbon engine).")

    frame_df = df.reindex(columns=FEATURE_COLUMNS)
    frame = FeatureFrame(
        frame_df,
        data_timestamps=compute_data_timestamps(d),
        data_cutoff=C.CUTOFF_DATE,
        source=f"engine.standins({d})",
    )
    frame.standin_notes = notes  # type: ignore[attr-defined]
    if verbose:
        print(f"standin frame: {len(frame)} customers from {d}")
        for n in notes:
            print(f"  NOTE: {n}")
    return frame


def _months_frame(start: pd.Series, end: pd.Timestamp) -> pd.Series:
    return (end.year - start.dt.year) * 12 + (end.month - start.dt.month) + 1


def main() -> None:
    frame = build_frame(verbose=True)
    print(f"rows={len(frame)} cols={len(FEATURE_COLUMNS)}")
    print("data_timestamps:", {k: str(v) for k, v in
                               frame.data_timestamps.items()})
    demo = frame.df[frame.df["fuel_type"] == "petrol"].head(2)
    for _, row in demo.iterrows():
        print(f"  {row['customer_id']}: fuel={row['fuel_type']} "
              f"miles={row['annual_mileage']} region={row['region']} "
              f"home={row['home_owner']} solar={row['has_solar_pv']}")


if __name__ == "__main__":
    main()
