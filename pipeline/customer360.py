"""
Customer 360 view (FR1) -- one row per customer.
Builds on top of features.csv and joins raw display fields.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

ARTIFACTS = C.ROOT / "artifacts"


def build_customer360(
    data_dir: Path = C.GENERATED_DIR,
    features_file: Path = ARTIFACTS / "features.csv",
    customer_ids: Optional[set[str]] = None
) -> pd.DataFrame:
    """
    Build the Customer 360 view.
    """
    cutoff = pd.Timestamp(C.CUTOFF_DATE)

    # 1. Read features.csv (the 42 columns)
    features_df = pd.read_csv(features_file)

    # 2. Customers raw fields
    customers_raw = pd.read_csv(data_dir / "customers.csv", low_memory=False)
    customers_raw = customers_raw[["customer_id", "postcode", "income_band", "sustainability_preference", "digital_usage", "customer_since"]]
    
    # Assert features has same customers as raw
    assert set(features_df["customer_id"]) == set(customers_raw["customer_id"]), "customer_ids in features file don't match customers.csv"

    if customer_ids is not None:
        features_df = features_df[features_df["customer_id"].isin(customer_ids)].copy()

    # 3. Vehicles raw field
    vehicles_raw = pd.read_csv(data_dir / "vehicles.csv", low_memory=False)
    vehicles_raw = vehicles_raw[["customer_id", "vehicle_type"]]
    
    # 4. Products raw fields
    products_raw = pd.read_csv(data_dir / "products.csv", low_memory=False)
    products_raw["start_date"] = pd.to_datetime(products_raw["start_date"], errors="coerce")
    products_raw = products_raw[(products_raw["start_date"] <= cutoff) & (products_raw["status"] == "active")]
    active_products = products_raw.groupby("customer_id")["product"].apply(lambda x: json.dumps(list(x))).rename("active_products").reset_index()

    # 5. Timestamps
    tx = pd.read_csv(data_dir / "transactions.csv", usecols=["customer_id", "date"], low_memory=False)
    tx["date"] = pd.to_datetime(tx["date"], errors="coerce")
    tx = tx[tx["date"] <= cutoff]
    last_txn = tx.groupby("customer_id")["date"].max().rename("last_transaction_date").reset_index()
    last_txn["last_transaction_date"] = last_txn["last_transaction_date"].dt.strftime('%Y-%m-%d')

    en = pd.read_csv(data_dir / "energy_usage.csv", usecols=["customer_id", "month"], low_memory=False)
    en["month"] = pd.to_datetime(en["month"], errors="coerce")
    en = en[en["month"] <= cutoff]
    last_en = en.groupby("customer_id")["month"].max().rename("last_energy_month").reset_index()
    last_en["last_energy_month"] = last_en["last_energy_month"].dt.strftime('%Y-%m-%d')

    dig = pd.read_csv(data_dir / "digital_usage.csv", usecols=["customer_id", "month"], low_memory=False)
    dig["month"] = pd.to_datetime(dig["month"], errors="coerce")
    dig = dig[dig["month"] <= cutoff]
    last_dig = dig.groupby("customer_id")["month"].max().rename("last_digital_month").reset_index()
    last_dig["last_digital_month"] = last_dig["last_digital_month"].dt.strftime('%Y-%m-%d')

    # Merge everything to features_df
    c360 = features_df.copy()
    c360 = c360.merge(customers_raw, on="customer_id", how="left")
    c360 = c360.merge(vehicles_raw, on="customer_id", how="left")
    c360 = c360.merge(active_products, on="customer_id", how="left")
    c360["active_products"] = c360["active_products"].fillna("[]")
    
    c360 = c360.merge(last_txn, on="customer_id", how="left")
    c360 = c360.merge(last_en, on="customer_id", how="left")
    c360 = c360.merge(last_dig, on="customer_id", how="left")
    c360["vehicles_as_of"] = cutoff.strftime('%Y-%m-%d')

    # Ensure postcode is district only
    c360["postcode"] = c360["postcode"].str.extract(r"^([A-Z0-9]+)", expand=False)
    
    # Fill empty text with empty string as per requirements
    c360["sustainability_preference"] = c360["sustainability_preference"].fillna("")
    c360["vehicle_type"] = c360["vehicle_type"].fillna("")

    # Sanity checks
    assert c360["customer_id"].is_unique, "Duplicate customer_id"
    assert len(c360) == len(features_df), "Row count mismatch"
    
    for col in features_df.columns:
        if features_df[col].isna().all():
            assert c360[col].isna().all(), f"Feature column {col} mismatch"
        else:
            pd.testing.assert_series_equal(c360[col], features_df[col], check_dtype=False, check_index=False)
            
    return c360


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or view Customer 360")
    parser.add_argument("--data", type=Path, default=C.GENERATED_DIR, help="Data directory")
    parser.add_argument("--features", type=Path, default=ARTIFACTS / "features.csv", help="Features file")
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "customer360.csv", help="Output file")
    parser.add_argument("--customer", type=str, help="Specific customer_id to print")
    args = parser.parse_args()

    customer_ids = {args.customer} if args.customer else None
    c360 = build_customer360(data_dir=args.data, features_file=args.features, customer_ids=customer_ids)
    
    if args.customer:
        if len(c360) == 0:
            print(f"Customer {args.customer} not found.")
        else:
            print(c360.iloc[0].to_dict())
    else:
        c360.to_csv(args.out, index=False)
        print(f"Customer 360 built: {len(c360)} customers, {len(c360.columns)} columns -> {args.out}")
