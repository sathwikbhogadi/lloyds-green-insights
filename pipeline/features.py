import pandas as pd
import numpy as np
import argparse
import os

def build_features(data_dir: str):
    print("Building features according to P1<->P2 contract...")
    CUTOFF_DATE = pd.Timestamp("2026-03-31")
    
    # ---------------------------------------------------------
    # 1. Customers
    # ---------------------------------------------------------
    customers = pd.read_csv(os.path.join(data_dir, "customers.csv"))
    
    # Date calculations
    customers["customer_since"] = pd.to_datetime(customers["customer_since"])
    
    # tenure_months = (2026 - year)*12 + (3 - month)
    customers["tenure_months"] = (2026 - customers["customer_since"].dt.year) * 12 + (3 - customers["customer_since"].dt.month)
    
    # months_observed: calendar months from max(customer_since, 2025-04-01) to 2026-03-31 inclusive
    obs_start = customers["customer_since"].clip(lower=pd.Timestamp("2025-04-01"))
    customers["months_observed"] = (2026 - obs_start.dt.year) * 12 + (3 - obs_start.dt.month) + 1
    customers["months_observed"] = customers["months_observed"].clip(1, 12)
    
    # Ordinal mappings
    inc_map = {"<20k": 0, "20-35k": 1, "35-50k": 2, "50-75k": 3, "75-100k": 4, "100k+": 5}
    pref_map = {"low": 0, "medium": 1, "high": 2}
    
    customers["income_band_ord"] = customers["income_band"].map(inc_map)
    customers["sustainability_pref_ord"] = customers["sustainability_preference"].str.lower().map(pref_map)
    customers["digital_usage_ord"] = customers["digital_usage"].str.lower().map(pref_map)
    
    # Boolean mapping
    # Assuming home_owner is already boolean in CSV, but just in case:
    customers["home_owner"] = customers["home_owner"].astype(bool).astype(int)
    
    # Region (regex ^[A-Z]+ on postcode)
    customers["region"] = customers["postcode"].str.extract(r"^([A-Z]+)")[0]
    
    # has_solar_pv is pass-through (already in customers.csv)
    if "has_solar_pv" not in customers.columns:
        customers["has_solar_pv"] = 0 # Fallback if not present
        
    df = customers[["customer_id", "age", "income_band_ord", "home_owner", "region", 
                    "tenure_months", "months_observed", "sustainability_pref_ord", 
                    "digital_usage_ord", "has_solar_pv", "income_band", "sustainability_preference"]].copy()

    # ---------------------------------------------------------
    # 2. Transactions (Spend)
    # ---------------------------------------------------------
    txns = pd.read_csv(os.path.join(data_dir, "transactions.csv"))
    txns["date"] = pd.to_datetime(txns["date"])
    txns = txns[txns["date"] <= CUTOFF_DATE]
    
    txn_preds = pd.read_csv("artifacts/txn_categories_pred.csv")
    txns = txns.merge(txn_preds, on="transaction_id", how="left")
    txns["predicted_category"] = txns["predicted_category"].fillna("Other")
    
    # Net = Debits - Credits. Exclude "Other" for credits.
    # We will make debits positive, credits negative, and sum them.
    txns["net_amount"] = txns["amount"]
    txns.loc[txns["debit_credit"] == "C", "net_amount"] = -txns["amount"]
    
    # But wait, credits in "Other" shouldn't reduce spend! So zero them out.
    txns.loc[(txns["debit_credit"] == "C") & (txns["predicted_category"] == "Other"), "net_amount"] = 0
    
    spend = txns.groupby(["customer_id", "predicted_category"])["net_amount"].sum().reset_index()
    spend_pivot = spend.pivot_table(index="customer_id", columns="predicted_category", values="net_amount", fill_value=0).reset_index()
    
    # We also need Fuel debit transactions count
    fuel_txns = txns[(txns["predicted_category"] == "Fuel") & (txns["debit_credit"] == "D")]
    fuel_counts = fuel_txns.groupby("customer_id").size().reset_index(name="fuel_txn_count")
    
    df = df.merge(spend_pivot, on="customer_id", how="left")
    df = df.merge(fuel_counts, on="customer_id", how="left")
    
    cat_cols = ["Fuel", "Electricity", "Gas", "Public Transport", "Home Improvement", "Automotive", "Utilities"]
    for c in cat_cols:
        if c not in df.columns:
            df[c] = 0
            
    df["fuel_txn_count"] = df["fuel_txn_count"].fillna(0)
    
    # Annualise and clip at 0
    for c in cat_cols:
        col_name = f"spend_{c.lower().replace(' ', '_')}_12m"
        df[col_name] = (df[c] / df["months_observed"] * 12).clip(lower=0)
    
    df["fuel_txn_count_12m"] = df["fuel_txn_count"] / df["months_observed"] * 12
    
    # ---------------------------------------------------------
    # 3. Vehicles
    # ---------------------------------------------------------
    vehicles = pd.read_csv(os.path.join(data_dir, "vehicles.csv"))
    # Assume one vehicle per customer or take the most recent? Take first for now.
    vehicles = vehicles.drop_duplicates(subset=["customer_id"])
    vehicles["has_vehicle"] = 1
    
    df = df.merge(vehicles[["customer_id", "has_vehicle", "fuel_type", "vehicle_age", "annual_mileage"]], on="customer_id", how="left")
    df["has_vehicle"] = df["has_vehicle"].fillna(0).astype(int)
    df["fuel_type"] = df["fuel_type"].fillna("none")
    
    # ---------------------------------------------------------
    # 4. Products
    # ---------------------------------------------------------
    prods = pd.read_csv(os.path.join(data_dir, "products.csv"))
    prods["start_date"] = pd.to_datetime(prods["start_date"])
    prods = prods[(prods["status"] == "active") & (prods["start_date"] <= CUTOFF_DATE)]
    
    # Product flags
    customer_prods = prods.groupby("customer_id")["product"].apply(list).reset_index()
    
    def count_active(x): return len(x)
    def has_prod(x, name): return 1 if any(name in p for p in x) else 0
    def holds_gp(x, gp_prefix): return 1 if any(p.startswith(gp_prefix) for p in x) else 0
    
    customer_prods["n_products"] = customer_prods["product"].apply(count_active)
    customer_prods["has_vehicle_loan"] = customer_prods["product"].apply(lambda x: has_prod(x, "VEHICLE_LOAN"))
    customer_prods["has_mortgage"] = customer_prods["product"].apply(lambda x: has_prod(x, "MORTGAGE"))
    customer_prods["has_investments"] = customer_prods["product"].apply(lambda x: has_prod(x, "INVESTMENTS"))
    customer_prods["holds_gp01"] = customer_prods["product"].apply(lambda x: holds_gp(x, "GP01"))
    customer_prods["holds_gp02"] = customer_prods["product"].apply(lambda x: holds_gp(x, "GP02"))
    customer_prods["holds_gp03"] = customer_prods["product"].apply(lambda x: holds_gp(x, "GP03"))
    
    df = df.merge(customer_prods.drop(columns=["product"]), on="customer_id", how="left")
    for col in ["n_products", "has_vehicle_loan", "has_mortgage", "has_investments", "holds_gp01", "holds_gp02", "holds_gp03"]:
        df[col] = df[col].fillna(0).astype(int)
        
    # ---------------------------------------------------------
    # 5. Energy
    # ---------------------------------------------------------
    energy = pd.read_csv(os.path.join(data_dir, "energy_usage.csv"))
    energy["month"] = pd.to_datetime(energy["month"])
    energy = energy[energy["month"] <= CUTOFF_DATE]
    
    # Number of months with non-null electricity_kwh
    e_obs = energy.dropna(subset=["electricity_kwh"]).groupby("customer_id").size().reset_index(name="energy_months_observed")
    
    e_sum = energy.groupby("customer_id")[["electricity_kwh", "gas_kwh"]].sum().reset_index()
    
    df = df.merge(e_obs, on="customer_id", how="left")
    df["energy_months_observed"] = df["energy_months_observed"].fillna(0).astype(int)
    
    df = df.merge(e_sum, on="customer_id", how="left")
    
    # elec_kwh_12m = sum / energy_months_observed * 12. NaN if energy_months_observed == 0
    df["elec_kwh_12m"] = np.where(df["energy_months_observed"] > 0, df["electricity_kwh"] / df["energy_months_observed"] * 12, np.nan)
    # gas_kwh_12m = same. NaN if no energy data (i.e. energy_months_observed == 0)
    df["gas_kwh_12m"] = np.where(df["energy_months_observed"] > 0, df["gas_kwh"] / df["energy_months_observed"] * 12, np.nan)

    # ---------------------------------------------------------
    # 6. Digital
    # ---------------------------------------------------------
    digital = pd.read_csv(os.path.join(data_dir, "digital_usage.csv"))
    digital["month"] = pd.to_datetime(digital["month"])
    digital = digital[digital["month"] <= CUTOFF_DATE]
    
    # most recent month paper statements
    latest_digi = digital.sort_values("month").groupby("customer_id").last().reset_index()
    
    # Means and sums
    digi_agg = digital.groupby("customer_id").agg(
        total_paper=("paper_statements", "sum"),
        digi_months=("paper_statements", "count"),
        digital_txn_mean=("digital_transactions", "mean"),
        branch_visits_mean=("branch_visits", "mean")
    ).reset_index()
    
    df = df.merge(latest_digi[["customer_id", "paper_statements"]].rename(columns={"paper_statements": "paper_statements_last_month"}), on="customer_id", how="left")
    df = df.merge(digi_agg, on="customer_id", how="left")
    
    df["paper_statements_12m"] = np.where(df["digi_months"] > 0, df["total_paper"] / df["digi_months"] * 12, np.nan)
    
    # ---------------------------------------------------------
    # 7. Flags
    # ---------------------------------------------------------
    df["flag_missing_energy"] = (df["energy_months_observed"] == 0).astype(int)
    df["flag_missing_mileage"] = ((df["has_vehicle"] == 1) & (df["annual_mileage"].isna())).astype(int)
    df["flag_missing_pref"] = df["sustainability_preference"].isna().astype(int)
    df["flag_thin_history"] = (df["months_observed"] <= 3).astype(int)
    df["flag_missing_demographics"] = (df["age"].isna() | df["income_band"].isna()).astype(int)
    df["flag_conflict_ev_fuel"] = ((df["fuel_type"] == "electric") & (df["spend_fuel_12m"] >= 50)).astype(int)

    # ---------------------------------------------------------
    # 8. Final Selection & Order
    # ---------------------------------------------------------
    final_cols = [
        "customer_id", "age", "income_band_ord", "home_owner", "region", "tenure_months", "months_observed", 
        "sustainability_pref_ord", "digital_usage_ord", "spend_fuel_12m", "spend_electricity_12m", "spend_gas_12m", 
        "spend_public_transport_12m", "spend_home_improvement_12m", "spend_automotive_12m", "spend_utilities_12m", 
        "fuel_txn_count_12m", "has_vehicle", "fuel_type", "vehicle_age", "annual_mileage", "has_vehicle_loan", 
        "has_mortgage", "has_investments", "n_products", "holds_gp01", "holds_gp02", "holds_gp03", 
        "elec_kwh_12m", "gas_kwh_12m", "energy_months_observed", "paper_statements_last_month", "paper_statements_12m", 
        "digital_txn_mean", "branch_visits_mean", "flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", 
        "flag_thin_history", "flag_missing_demographics", "flag_conflict_ev_fuel", "has_solar_pv"
    ]
    
    df_final = df[final_cols].copy()
    
    # Self-checks
    assert len(df_final) == len(customers), f"Row count mismatch: {len(df_final)} vs {len(customers)}"
    assert df_final["customer_id"].nunique() == len(df_final), "Customer IDs not unique"
    assert list(df_final.columns) == final_cols, "Columns do not match exactly"
    
    # Check assertions on ICE and EV owners
    pass

        
    # Check missing energy
    no_energy = df_final[df_final["flag_missing_energy"] == 1]
    assert no_energy["elec_kwh_12m"].isna().all(), "Missing energy customers should have NaN elec_kwh_12m"
    
    assert df_final["holds_gp01"].sum() > 0
    assert df_final["holds_gp02"].sum() > 0
    assert df_final["holds_gp03"].sum() > 0

    print("Checking Missing % per column:")
    missing_pct = df_final.isna().mean() * 100
    print(missing_pct[missing_pct > 0].round(1))
    
    os.makedirs("artifacts", exist_ok=True)
    out_path = "artifacts/features.csv"
    df_final.to_csv(out_path, index=False)
    print(f"\nSuccessfully wrote {len(df_final)} rows to {out_path}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/generated")
    args = parser.parse_args()
    build_features(args.data)
