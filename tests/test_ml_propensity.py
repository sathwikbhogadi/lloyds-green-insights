import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import sys

# Ensure models module can be imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.propensity import load_and_prep_data

def create_fake_data(tmp_path):
    generated = tmp_path / "data" / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    
    # Fake labels
    labels = pd.DataFrame({
        "customer_id": [f"C{i:03d}" for i in range(1, 101)],
        "product_id": ["GP01"] * 100,
        "applicable": [True] * 90 + [False] * 10,
        "take_up": np.random.randint(0, 2, 100)
    })
    
    # Fake splits
    splits = pd.DataFrame({
        "customer_id": [f"C{i:03d}" for i in range(1, 101)],
        "split": ["train"] * 70 + ["val"] * 15 + ["test"] * 15
    })
    
    # Fake features
    features = pd.DataFrame({
        "customer_id": [f"C{i:03d}" for i in range(1, 101)],
        "age": np.random.randint(18, 80, 100),
        "income_band_ord": np.random.randint(0, 5, 100),
        "home_owner": np.random.randint(0, 2, 100),
        "region": ["London", "North West", "Scotland", "Wales"] * 25,
        "tenure_months": np.random.randint(1, 120, 100),
        "months_observed": 12,
        "sustainability_pref_ord": [0, 1, 2, np.nan] * 25,
        "digital_usage_ord": np.random.randint(0, 3, 100),
        "spend_fuel_12m": np.random.uniform(0, 2000, 100),
        "spend_electricity_12m": np.random.uniform(0, 1000, 100),
        "spend_gas_12m": np.random.uniform(0, 1000, 100),
        "spend_public_transport_12m": np.random.uniform(0, 500, 100),
        "spend_home_improvement_12m": np.random.uniform(0, 5000, 100),
        "spend_automotive_12m": np.random.uniform(0, 2000, 100),
        "spend_utilities_12m": np.random.uniform(0, 1500, 100),
        "fuel_txn_count_12m": np.random.randint(0, 50, 100),
        "has_vehicle": np.random.randint(0, 2, 100),
        "fuel_type": ["petrol", "diesel", "hybrid", "electric", "none"] * 20,
        "vehicle_age": np.random.randint(1, 15, 100),
        "annual_mileage": [10000, 5000, np.nan, 12000] * 25,
        "has_vehicle_loan": np.random.randint(0, 2, 100),
        "has_mortgage": np.random.randint(0, 2, 100),
        "has_investments": np.random.randint(0, 2, 100),
        "n_products": np.random.randint(1, 5, 100),
        "holds_gp01": np.random.randint(0, 2, 100),
        "holds_gp02": np.random.randint(0, 2, 100),
        "holds_gp03": np.random.randint(0, 2, 100),
        "elec_kwh_12m": np.random.uniform(1000, 5000, 100),
        "gas_kwh_12m": np.random.uniform(2000, 15000, 100),
        "energy_months_observed": 12,
        "paper_statements_last_month": np.random.randint(0, 5, 100),
        "paper_statements_12m": np.random.randint(0, 60, 100),
        "digital_txn_mean": np.random.uniform(0, 100, 100),
        "branch_visits_mean": np.random.uniform(0, 5, 100),
        "flag_missing_energy": 0,
        "flag_missing_mileage": 0,
        "flag_missing_pref": 0,
        "flag_thin_history": 0,
        "flag_missing_demographics": 0,
        "flag_conflict_ev_fuel": 0,
        "has_solar_pv": 0
    })
    
    labels.to_csv(generated / "labels_takeup.csv", index=False)
    splits.to_csv(generated / "splits.csv", index=False)
    features.to_csv(artifacts / "features.csv", index=False)
    
    return tmp_path

def test_missing_column_fails(tmp_path):
    base_dir = create_fake_data(tmp_path)
    df = pd.read_csv(base_dir / "artifacts" / "features.csv")
    df = df.drop(columns=["age"])
    df.to_csv(base_dir / "artifacts" / "features.csv", index=False)
    
    with pytest.raises(ValueError, match="Missing columns in features"):
        load_and_prep_data("GP01", base_dir)

def test_data_prep_no_leakage(tmp_path):
    base_dir = create_fake_data(tmp_path)
    X_train, y_train, X_val, y_val = load_and_prep_data("GP01", base_dir)
    
    # Check no overlap between train and val
    assert len(set(X_train.index).intersection(set(X_val.index))) == 0
    # Check sizes roughly match splits
    assert len(X_train) <= 70
    assert len(X_val) <= 15
