"""
Feature Engineering (Feature Store)

Transforms the Customer 360 view into an ML-ready feature matrix.
Crucially, it fits encoders (for categoricals) ONLY on the training split
to prevent data leakage, and preserves NaNs for LightGBM.

Usage:
    from pipeline.features import build_features
    
    # Returns 3 ML-ready dataframes
    train_x, val_x, test_x = build_features()
"""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from pipeline.customer360 import build_customer360
from pipeline.splits import split_dataframe


def define_feature_sets() -> dict[str, list[str]]:
    """
    Defines exactly which features are used for which product model.
    The ML team (P2) will use this to subset the dataframe.
    """
    shared = [
        "age", "income_band_enc", "sustainability_pref_enc", 
        "customer_tenure_days", "is_thin_file",
        "total_debit_spend_12m", "total_credit_12m", "region_enc"
    ]
    
    return {
        "GP01": shared + [ # EV Finance
            "spend_fuel_12m", "txn_count_fuel_12m", "spend_automotive_12m", 
            "spend_public_transport_12m", "annual_mileage", "vehicle_age", 
            "has_vehicle_loan", "fuel_type_enc", "has_vehicle"
        ],
        "GP02": shared + [ # Green Home
            "total_electricity_kwh", "total_gas_kwh", "total_energy_spend_12m",
            "spend_home_improvement_12m", "txn_count_home_improvement_12m",
            "has_mortgage", "is_home_owner"
        ],
        "GP03": shared + [ # Solar Finance
            "total_electricity_kwh", "total_energy_spend_12m",
            "is_home_owner", "holds_GP03"  # holds_GP03 = existing solar
        ],
        "GP04": shared + [ # Paperless
            "latest_paper_statements", "avg_digital_statements",
            "avg_digital_transactions", "avg_branch_visits",
            "digital_usage_enc"
        ]
    }


def build_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads C360, engineers features, encodes categoricals (fit on train only),
    and returns (train_x, val_x, test_x).
    """
    print("Building features from Customer 360 view...")
    c360 = build_customer360()
    
    # ---------------------------------------------------------
    # 1. Custom derived features
    # ---------------------------------------------------------
    
    # Energy spend = electricity spend + gas spend (from transactions)
    # C360 pivoted categories, if missing, default to 0
    e_spend = c360.get("spend_electricity_12m", 0)
    g_spend = c360.get("spend_gas_12m", 0)
    c360["total_energy_spend_12m"] = e_spend + g_spend
    
    # Ensure boolean/string flags are properly typed before encoding
    c360["is_home_owner"] = (c360["home_owner"] == "yes").astype(int)
    
    # Fill missing numeric columns (like spend) with 0 where appropriate
    # NOTE: We DO NOT fill missing energy or mileage with 0, LightGBM needs the NaNs!
    spend_cols = [c for c in c360.columns if "spend" in c or "txn_count" in c]
    c360[spend_cols] = c360[spend_cols].fillna(0)
    
    # ---------------------------------------------------------
    # 2. Split data before encoding to prevent leakage!
    # ---------------------------------------------------------
    train_df, val_df, test_df = split_dataframe(c360, id_col="customer_id")
    
    # ---------------------------------------------------------
    # 3. Encode categoricals (Fit on TRAIN ONLY)
    # ---------------------------------------------------------
    
    # Define ordinal mappings so there's logical order where possible
    mappings = {
        "income_band": ["<30k", "30k-60k", "60k-100k", ">100k"],
        "sustainability_preference": ["Low", "Medium", "High"],
        "digital_usage": ["Low", "Medium", "High"]
    }
    
    # 3a. Ordered Categoricals
    for col, categories in mappings.items():
        enc_col = col.replace("preference", "pref") + "_enc"
        
        # We manually map these to preserve order and handle NaNs safely
        mapping_dict = {val: i for i, val in enumerate(categories)}
        train_df[enc_col] = train_df[col].map(mapping_dict)
        val_df[enc_col]   = val_df[col].map(mapping_dict)
        test_df[enc_col]  = test_df[col].map(mapping_dict)
        
    # 3b. Unordered Categoricals (region, fuel_type)
    unordered_cats = ["region", "fuel_type"]
    
    # Fill NaNs with a string "MISSING" so the encoder treats it as a category 
    # (LightGBM can handle it as a distinct category)
    for col in unordered_cats:
        train_df[col] = train_df[col].fillna("MISSING")
        val_df[col]   = val_df[col].fillna("MISSING")
        test_df[col]  = test_df[col].fillna("MISSING")
        
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    
    # Fit only on train
    encoder.fit(train_df[unordered_cats])
    
    # Transform all
    enc_cols = [c + "_enc" for c in unordered_cats]
    train_df[enc_cols] = encoder.transform(train_df[unordered_cats])
    val_df[enc_cols]   = encoder.transform(val_df[unordered_cats])
    test_df[enc_cols]  = encoder.transform(test_df[unordered_cats])
    
    # ---------------------------------------------------------
    # 4. Final selection
    # ---------------------------------------------------------
    # Drop original raw categorical strings and IDs to avoid passing them to ML models
    cols_to_drop = list(mappings.keys()) + unordered_cats + ["postcode", "postcode_area", "home_owner"]
    
    train_x = train_df.drop(columns=cols_to_drop, errors="ignore").set_index("customer_id")
    val_x = val_df.drop(columns=cols_to_drop, errors="ignore").set_index("customer_id")
    test_x = test_df.drop(columns=cols_to_drop, errors="ignore").set_index("customer_id")
    
    print(f"Features built successfully. Output shapes: Train {train_x.shape}, Val {val_x.shape}, Test {test_x.shape}")
    
    return train_x, val_x, test_x


# ------------------------------------------------------------------ self-test
if __name__ == "__main__":
    train_x, val_x, test_x = build_features()
    
    features_dict = define_feature_sets()
    
    # Validate that all required features actually exist in the dataframe
    print("\nValidating feature sets...")
    for product, features in features_dict.items():
        missing = [f for f in features if f not in train_x.columns]
        assert not missing, f"Product {product} is missing features: {missing}"
        print(f"  {product}: {len(features)} features OK.")
        
    print("\nOK features.py self-test passed.")
