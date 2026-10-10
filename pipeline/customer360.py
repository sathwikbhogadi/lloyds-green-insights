"""
Customer 360 view (FR1) -- one row per customer.

Merges:
  customers.csv  + vehicles.csv  + products.csv
  + energy_usage.csv + digital_usage.csv + postcode_regions.csv

All temporal aggregations respect CUTOFF_DATE: only data with
date <= config.CUTOFF_DATE is used.

Output: a single pd.DataFrame with customer_id as the index,
ready for feature engineering (pipeline/features.py) or direct
display in the Customer 360 tab (FR1).

Usage:
    from pipeline.customer360 import build_customer360
    c360 = build_customer360()               # full 20K
    c360 = build_customer360(customer_ids={"C10000","C10001"})  # subset
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


# ------------------------------------------------------------------ helpers
def _read(name: str) -> pd.DataFrame:
    """Load a CSV from the generated directory."""
    return pd.read_csv(C.GENERATED_DIR / name, low_memory=False)


def _parse_date(series: pd.Series) -> pd.Series:
    """Parse a date column, coercing errors to NaT."""
    return pd.to_datetime(series, errors="coerce")


# ------------------------------------------------------------------ loaders
def _load_customers() -> pd.DataFrame:
    """
    Load base customer demographics.
    Columns: customer_id, age, income_band, postcode, home_owner,
             customer_since, sustainability_preference, digital_usage
    """
    df = _read("customers.csv")
    df["customer_since"] = _parse_date(df["customer_since"])
    return df


def _load_vehicles() -> pd.DataFrame:
    """
    Load vehicle data. Not all customers have a vehicle.
    Columns: customer_id, vehicle_type, fuel_type, vehicle_age, annual_mileage
    """
    df = _read("vehicles.csv")
    return df


def _aggregate_products(cutoff: pd.Timestamp) -> pd.DataFrame:
    """
    Aggregate products.csv into one row per customer.

    Produces:
      - n_products          : count of active products
      - total_balance       : sum of balances across products
      - has_mortgage         : 1/0 flag
      - has_vehicle_loan     : 1/0 flag
      - has_savings          : 1/0 flag
      - has_investments      : 1/0 flag
      - has_credit_card      : 1/0 flag
      - holds_GP01 .. holds_GP04 : 1/0 flags for each green product
    """
    df = _read("products.csv")
    df["start_date"] = _parse_date(df["start_date"])

    # Only products started on or before the cutoff
    df = df[df["start_date"] <= cutoff].copy()

    # Only active products
    df = df[df["status"] == "active"].copy()

    agg = df.groupby("customer_id").agg(
        n_products=("product", "count"),
        total_balance=("balance", "sum"),
    )

    # Product-type flags
    product_types = ["mortgage", "vehicle_loan", "savings", "investments", "credit_card"]
    for ptype in product_types:
        col = f"has_{ptype}"
        mask = df["product"].str.lower().str.replace(" ", "_") == ptype
        flag = df[mask].groupby("customer_id").size().clip(upper=1)
        agg[col] = flag
    agg[["has_" + p for p in product_types]] = agg[["has_" + p for p in product_types]].fillna(0).astype(int)

    # Green product flags (GP01-GP04)
    for gp_id, gp_name in C.REQUIRED_PRODUCTS.items():
        col = f"holds_{gp_id}"
        mask = df["product"].str.upper() == gp_id
        flag = df[mask].groupby("customer_id").size().clip(upper=1)
        agg[col] = flag
    gp_cols = [f"holds_{gp}" for gp in C.REQUIRED_PRODUCTS]
    agg[gp_cols] = agg[gp_cols].fillna(0).astype(int)

    return agg.reset_index()


def _aggregate_energy(cutoff: pd.Timestamp) -> pd.DataFrame:
    """
    Aggregate energy_usage.csv into one row per customer.

    Produces:
      - has_energy_data       : 1/0
      - months_of_energy_data : count of months with data
      - total_electricity_kwh : sum
      - total_gas_kwh         : sum
      - avg_electricity_kwh   : mean per month
      - avg_gas_kwh           : mean per month
    """
    df = _read("energy_usage.csv")
    df["month"] = _parse_date(df["month"])
    df = df[df["month"] <= cutoff].copy()

    agg = df.groupby("customer_id").agg(
        months_of_energy_data=("month", "nunique"),
        total_electricity_kwh=("electricity_kwh", "sum"),
        total_gas_kwh=("gas_kwh", "sum"),
        avg_electricity_kwh=("electricity_kwh", "mean"),
        avg_gas_kwh=("gas_kwh", "mean"),
    )
    agg["has_energy_data"] = 1
    return agg.reset_index()


def _aggregate_digital(cutoff: pd.Timestamp) -> pd.DataFrame:
    """
    Aggregate digital_usage.csv into one row per customer.

    Produces:
      - avg_digital_statements   : mean
      - avg_paper_statements     : mean
      - avg_digital_transactions : mean
      - avg_branch_visits        : mean
      - latest_paper_statements  : paper_statements from most recent month
      - latest_digital_transactions : digital_transactions from most recent month
    """
    df = _read("digital_usage.csv")
    df["month"] = _parse_date(df["month"])
    df = df[df["month"] <= cutoff].copy()

    # Overall averages
    agg = df.groupby("customer_id").agg(
        avg_digital_statements=("digital_statements", "mean"),
        avg_paper_statements=("paper_statements", "mean"),
        avg_digital_transactions=("digital_transactions", "mean"),
        avg_branch_visits=("branch_visits", "mean"),
    )

    # Latest month values (for paperless product)
    latest_idx = df.groupby("customer_id")["month"].idxmax()
    latest = df.loc[latest_idx, ["customer_id", "paper_statements", "digital_transactions"]].copy()
    latest = latest.rename(columns={
        "paper_statements": "latest_paper_statements",
        "digital_transactions": "latest_digital_transactions",
    }).set_index("customer_id")

    agg = agg.join(latest)
    return agg.reset_index()


def _load_postcode_regions() -> pd.DataFrame:
    """
    Load postcode_regions.csv for the postcode-area -> region mapping.
    Columns: postcode_area, region
    """
    return _read("postcode_regions.csv")


def _aggregate_transactions(cutoff: pd.Timestamp) -> pd.DataFrame:
    """
    Aggregate transactions.csv into one row per customer.
    Implements FR2: Transaction Categorization via Regex mapping.
    """
    df = _read("transactions.csv")
    df["date"] = _parse_date(df["date"])
    df = df[df["date"] <= cutoff].copy()
    
    # -------------------------------------------------------------
    # FR2: Transaction Categorization
    # -------------------------------------------------------------
    # We must map raw merchant descriptions to one of:
    # Fuel, Electricity, Gas, Public Transport, Home Improvement, Automotive, Utilities, Other
    
    desc = df["merchant_description"].str.lower()
    
    # Pre-allocate as "Other"
    df["category"] = "Other"
    
    # Simple regex rules based on common UK merchants in the dataset
    df.loc[desc.str.contains("esso|bp|shell|texaco|petrol|fuel"), "category"] = "Fuel"
    df.loc[desc.str.contains("octopus|british gas|edf|eon|e.on|ovo|scottish power|bulb|energy"), "category"] = "Electricity"
    # Gas is tricky because of British Gas, but we will assume energy providers cover electricity/dual fuel, 
    # and explicit ' gas ' or 'calor' goes to Gas.
    df.loc[desc.str.contains(r"\bgas\b|calor"), "category"] = "Gas"
    df.loc[desc.str.contains("train|rail|tfl|bus|coach|national express|tube|gwr|lner"), "category"] = "Public Transport"
    df.loc[desc.str.contains("b&q|wickes|homebase|screwfix|toolstation|ikea|diy"), "category"] = "Home Improvement"
    df.loc[desc.str.contains("garage|motors|kwit fit|halfords|auto|car|parts|mot"), "category"] = "Automotive"
    df.loc[desc.str.contains("water|council tax|telecom|broadband|virgin media|bt\b|sky\b|talktalk|utilities"), "category"] = "Utilities"
    
    # -- overall summaries --
    debits = df[df["debit_credit"] == "D"]
    credits = df[df["debit_credit"] == "C"]

    overall_debit = debits.groupby("customer_id")["amount"].agg(
        total_debit_spend_12m="sum",
        n_debit_txns_12m="count",
        avg_debit_txn_12m="mean",
    )
    overall_credit = credits.groupby("customer_id")["amount"].agg(
        total_credit_12m="sum",
        n_credit_txns_12m="count",
    )

    # -- category-level spend (debits only, since spend = debits) --
    cat_spend = (
        debits
        .groupby(["customer_id", "category"])["amount"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "spend", "count": "txn_count"})
        .reset_index()
    )

    # Pivot into wide format: one column per category
    spend_pivot = cat_spend.pivot_table(
        index="customer_id",
        columns="category",
        values="spend",
        aggfunc="sum",
        fill_value=0,
    )
    spend_pivot.columns = [f"spend_{c.lower().replace(' ', '_')}_12m" for c in spend_pivot.columns]

    count_pivot = cat_spend.pivot_table(
        index="customer_id",
        columns="category",
        values="txn_count",
        aggfunc="sum",
        fill_value=0,
    )
    count_pivot.columns = [f"txn_count_{c.lower().replace(' ', '_')}_12m" for c in count_pivot.columns]

    # Combine all
    agg = overall_debit.join(overall_credit, how="outer")
    agg = agg.join(spend_pivot, how="outer")
    agg = agg.join(count_pivot, how="outer")

    return agg.reset_index()


# ------------------------------------------------------------------ main builder
def build_customer360(
    customer_ids: Optional[set[str]] = None,
) -> pd.DataFrame:
    """
    Build the Customer 360 view.

    Parameters
    ----------
    customer_ids : set of str, optional
        If provided, only build the view for these customer IDs.
        Useful for debugging or single-customer lookups.

    Returns
    -------
    pd.DataFrame
        One row per customer with all merged/aggregated fields.
    """
    cutoff = pd.Timestamp(C.CUTOFF_DATE)

    # 1. Base table: customers
    c360 = _load_customers()
    if customer_ids is not None:
        c360 = c360[c360["customer_id"].isin(customer_ids)].copy()

    n_base = len(c360)

    # 2. Derive postcode_area for region join
    c360["postcode_area"] = c360["postcode"].str.extract(r"^([A-Z]+)", expand=False)

    # 3. Join postcode -> region
    regions = _load_postcode_regions()
    c360 = c360.merge(regions, on="postcode_area", how="left")

    # 4. Customer tenure (days from customer_since to cutoff)
    c360["customer_tenure_days"] = (cutoff - c360["customer_since"]).dt.days
    c360["is_thin_file"] = (c360["customer_tenure_days"] < 90).astype(int)

    # 5. Left-join vehicles (not all customers own one)
    vehicles = _load_vehicles()
    c360 = c360.merge(vehicles, on="customer_id", how="left")
    c360["has_vehicle"] = c360["vehicle_type"].notna().astype(int)

    # 6. Left-join products (aggregated)
    products = _aggregate_products(cutoff)
    c360 = c360.merge(products, on="customer_id", how="left")
    # Customers with no products get 0 for counts/flags
    int_cols = ["n_products", "has_mortgage", "has_vehicle_loan", "has_savings",
                "has_investments", "has_credit_card"] + [f"holds_{gp}" for gp in C.REQUIRED_PRODUCTS]
    for col in int_cols:
        if col in c360.columns:
            c360[col] = c360[col].fillna(0).astype(int)
    c360["total_balance"] = c360["total_balance"].fillna(0.0)

    # 7. Left-join energy usage (aggregated)
    energy = _aggregate_energy(cutoff)
    c360 = c360.merge(energy, on="customer_id", how="left")
    c360["has_energy_data"] = c360["has_energy_data"].fillna(0).astype(int)

    # 8. Left-join digital usage (aggregated)
    digital = _aggregate_digital(cutoff)
    c360 = c360.merge(digital, on="customer_id", how="left")

    # 9. Left-join transaction aggregates
    txn_agg = _aggregate_transactions(cutoff)
    c360 = c360.merge(txn_agg, on="customer_id", how="left")

    # 10. Sanity checks
    assert len(c360) == n_base, (
        f"Row count changed during merges: {n_base} -> {len(c360)}. "
        "Check for duplicate customer_ids in a joined table."
    )

    print(f"Customer 360 built: {len(c360)} customers, {len(c360.columns)} columns")
    return c360


# ------------------------------------------------------------------ self-test
if __name__ == "__main__":
    c360 = build_customer360()
    print(f"\nShape: {c360.shape}")
    print(f"Columns ({len(c360.columns)}):")
    for col in sorted(c360.columns):
        non_null = c360[col].notna().sum()
        pct = 100 * non_null / len(c360)
        print(f"  {col:40s}  non-null: {non_null:6d}  ({pct:5.1f}%)")

    # Key checks
    assert c360["customer_id"].is_unique, "Duplicate customer IDs!"
    assert "region" in c360.columns, "Missing region column!"
    assert "has_vehicle" in c360.columns, "Missing has_vehicle flag!"
    assert "total_debit_spend_12m" in c360.columns, "Missing transaction aggregates!"
    print("\nOK customer360.py self-test passed.")
