import argparse
import logging
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils import resample
import lightgbm as lgb
import joblib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.confidence import compute_confidence

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

PRODUCT_FEATURES = {
    "GP01": ["spend_fuel_12m", "fuel_txn_count_12m", "annual_mileage", "has_vehicle", "fuel_type", "vehicle_age", 
             "has_vehicle_loan", "spend_automotive_12m", "income_band_ord", "age", "sustainability_pref_ord", "region",
             "flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history", 
             "flag_missing_demographics", "flag_conflict_ev_fuel"],
    "GP02": ["elec_kwh_12m", "gas_kwh_12m", "spend_utilities_12m", "spend_electricity_12m", "spend_gas_12m",
             "spend_home_improvement_12m", "has_mortgage", "income_band_ord", "age", "sustainability_pref_ord", "region",
             "flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history", 
             "flag_missing_demographics", "flag_conflict_ev_fuel"],
    "GP03": ["elec_kwh_12m", "spend_electricity_12m", "spend_utilities_12m", "has_mortgage", "income_band_ord", "age",
             "sustainability_pref_ord", "region",
             "flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history", 
             "flag_missing_demographics", "flag_conflict_ev_fuel"],
    "GP04": ["paper_statements_12m", "paper_statements_last_month", "digital_txn_mean", "branch_visits_mean",
             "digital_usage_ord", "age", "sustainability_pref_ord", "n_products",
             "flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history", 
             "flag_missing_demographics", "flag_conflict_ev_fuel"]
}

CATEGORICALS = ["region", "fuel_type"]

def load_data(product_id: str, base_dir: Path):
    data_dir = base_dir / "data" / "generated" if str(base_dir) == str(Path.cwd()) or not (base_dir / "labels_takeup.csv").exists() else base_dir
    artifacts_dir = Path.cwd() / "artifacts" 
    
    if (base_dir / "labels_takeup.csv").exists():
        data_dir = base_dir

    labels = pd.read_csv(data_dir / "labels_takeup.csv")
    splits = pd.read_csv(data_dir / "splits.csv")
    
    if (base_dir / "artifacts" / "features.csv").exists():
        features = pd.read_csv(base_dir / "artifacts" / "features.csv")
    else:
        features = pd.read_csv(artifacts_dir / "features.csv")
    
    required_cols = ["customer_id"] + PRODUCT_FEATURES[product_id]
    missing = [c for c in required_cols if c not in features.columns]
    if missing:
        raise ValueError(f"Missing columns in features.csv: {missing}")
    
    # We need ALL customers to score them and put in propensity_scores.csv
    # Only applicable ones are trained on.
    labels_prod = labels[labels["product_id"] == product_id].copy()
    
    df = labels_prod.merge(splits, on="customer_id").merge(features, on="customer_id")
    df.set_index("customer_id", inplace=True)
    return df

def prep_train_val(df, product_id: str):
    train_df = df[(df["split"] == "train") & (df["applicable"] == True)].copy()
    val_df = df[(df["split"] == "val") & (df["applicable"] == True)].copy()
    
    X_train = train_df[PRODUCT_FEATURES[product_id]].copy()
    y_train = train_df["take_up"].copy()
    X_val = val_df[PRODUCT_FEATURES[product_id]].copy()
    y_val = val_df["take_up"].copy()
    
    for cat_col in CATEGORICALS:
        if cat_col in X_train.columns:
            X_train[cat_col] = X_train[cat_col].astype("category")
            X_val[cat_col] = pd.Categorical(X_val[cat_col], categories=X_train[cat_col].cat.categories)
            
    return X_train, y_train, X_val, y_val

def prep_all(df, product_id: str, train_cats: dict):
    X_all = df[PRODUCT_FEATURES[product_id]].copy()
    for cat_col in CATEGORICALS:
        if cat_col in X_all.columns:
            X_all[cat_col] = pd.Categorical(X_all[cat_col], categories=train_cats[cat_col])
    return X_all

def train_logistic_regression(X_train, y_train):
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in CATEGORICALS if c in X_train.columns]
    
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler())
    ])
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ])
    
    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    clf.fit(X_train, y_train)
    return clf

def train_lightgbm(X_train, y_train):
    params = {
        "objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
        "random_state": 42, "n_estimators": 1000, "verbose": -1
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_iters = []
    
    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iters.append(model.best_iteration_)
        
    avg_estimators = int(np.mean(best_iters))
    logging.info(f"Optimal n_estimators from CV: {avg_estimators}")
    
    params["n_estimators"] = avg_estimators
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X_train, y_train)
    
    iso_cal = CalibratedClassifierCV(final_model, cv=5, method='isotonic')
    iso_cal.fit(X_train, y_train)
    
    sig_cal = CalibratedClassifierCV(final_model, cv=5, method='sigmoid')
    sig_cal.fit(X_train, y_train)
    
    iso_score = brier_score_loss(y_train, iso_cal.predict_proba(X_train)[:, 1])
    sig_score = brier_score_loss(y_train, sig_cal.predict_proba(X_train)[:, 1])
    
    if iso_score < sig_score:
        logging.info("Selected Isotonic calibration")
        return iso_cal, final_model
    else:
        logging.info("Selected Sigmoid calibration")
        return sig_cal, final_model

def get_bootstrap_cis(model, X, y, n_resamples=1000):
    rocs, prs = [], []
    preds = model.predict_proba(X)[:, 1]
    
    for i in range(n_resamples):
        idx = resample(np.arange(len(y)), random_state=i)
        y_b = y.iloc[idx]
        p_b = preds[idx]
        if len(np.unique(y_b)) == 2:
            rocs.append(roc_auc_score(y_b, p_b))
            prs.append(average_precision_score(y_b, p_b))
            
    return np.percentile(rocs, [2.5, 97.5]), np.percentile(prs, [2.5, 97.5])

def process_product(product_id: str, base_dir: Path):
    logging.info(f"--- Processing {product_id} ---")
    df = load_data(product_id, base_dir)
    X_train, y_train, X_val, y_val = prep_train_val(df, product_id)
    
    prevalence = y_train.mean()
    logging.info(f"Prevalence baseline (train take-up rate): {prevalence:.4f}")
    
    # Rule score baseline
    if product_id == "GP01":
        fuel_rank = X_val["spend_fuel_12m"].rank(pct=True).fillna(0)
        mileage_rank = X_val["annual_mileage"].rank(pct=True).fillna(0)
        rule_score = (fuel_rank + mileage_rank) / 2
        logging.info(f"Rule-score baseline ROC-AUC: {roc_auc_score(y_val, rule_score):.4f}")
    
    # Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train)
    lr_preds = lr_model.predict_proba(X_val)[:, 1]
    logging.info(f"Logistic Regression ROC-AUC: {roc_auc_score(y_val, lr_preds):.4f}")
    
    # LightGBM
    calibrated_lgb, raw_lgb = train_lightgbm(X_train, y_train)
    lgb_preds = calibrated_lgb.predict_proba(X_val)[:, 1]
    
    roc = roc_auc_score(y_val, lgb_preds)
    pr = average_precision_score(y_val, lgb_preds)
    brier = brier_score_loss(y_val, lgb_preds)
    
    threshold_10pct = np.percentile(lgb_preds, 90)
    top_10_preds = (lgb_preds >= threshold_10pct).astype(int)
    prec_10 = precision_score(y_val, top_10_preds, zero_division=0)
    lift_10 = prec_10 / prevalence if prevalence > 0 else 0
    
    roc_ci, pr_ci = get_bootstrap_cis(calibrated_lgb, X_val, y_val)
    
    logging.info(f"LightGBM ROC-AUC: {roc:.4f} (95% CI: {roc_ci[0]:.4f} - {roc_ci[1]:.4f})")
    logging.info(f"LightGBM PR-AUC:  {pr:.4f} (95% CI: {pr_ci[0]:.4f} - {pr_ci[1]:.4f}) | Base rate: {prevalence:.4f}")
    logging.info(f"Precision @ 10%: {prec_10:.4f}")
    logging.info(f"Lift @ 10%: {lift_10:.4f}x")
    logging.info(f"Brier Score: {brier:.4f}")
    
    if roc > 0.95:
        logging.warning("LEAKAGE ALARM: ROC-AUC is suspiciously high (>0.95). Investigate!")
        
    importances = raw_lgb.feature_importances_
    idx = np.argsort(importances)[::-1][:5]
    top_features = [(X_train.columns[i], importances[i]) for i in idx]
    logging.info(f"Top 5 LightGBM Features (Split): {top_features}")
    
    # Save models
    out_dir = Path.cwd() / "artifacts" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_lgb, out_dir / f"{product_id}_lgbm.joblib")
    joblib.dump(lr_model, out_dir / f"{product_id}_logreg.joblib")
    
    # Generate scores for all customers (early handover)
    train_cats = {c: X_train[c].cat.categories for c in CATEGORICALS if c in X_train.columns}
    X_all = prep_all(df, product_id, train_cats)
    
    prop_uncal = raw_lgb.predict_proba(X_all)[:, 1]
    prop = calibrated_lgb.predict_proba(X_all)[:, 1]
    lr_prob_all = lr_model.predict_proba(X_all)[:, 1]
    
    conf_df = compute_confidence(
        pd.Series(prop, index=X_all.index),
        pd.Series(lr_prob_all, index=X_all.index),
        X_all
    )
    
    scores = pd.DataFrame({
        "customer_id": df.index,
        "product_id": product_id,
        "split": df["split"],
        "propensity": prop,
        "propensity_uncalibrated": prop_uncal,
        "confidence": conf_df["confidence"],
        "agreement": conf_df["agreement"],
        "completeness": conf_df["completeness"],
        "reason_codes": "",
        "data_quality_codes": "",
        "evidence_json": "[]",
        "model_version": f"{product_id.lower()}-lgbm-v1"
    })
    
    return scores

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", default="GP01")
    parser.add_argument("--data", default="data/generated")
    args = parser.parse_args()
    
    base_dir = Path.cwd() if args.data == "data/generated" else Path(args.data).resolve()
    if args.data == "data/generated":
        base_dir = Path.cwd()
        
    products = ["GP01", "GP02", "GP03", "GP04"] if args.product == "all" else [args.product]
    
    all_scores = []
    for p in products:
        scores = process_product(p, base_dir)
        all_scores.append(scores)
        
    final_scores = pd.concat(all_scores, ignore_index=True)
    
    csv_path = Path.cwd() / "artifacts" / "propensity_scores.csv"
    if csv_path.exists() and args.product != "all":
        # Load existing and overwrite current product
        existing = pd.read_csv(csv_path)
        existing = existing[~existing["product_id"].isin(products)]
        final_scores = pd.concat([existing, final_scores], ignore_index=True)
        
    final_scores.to_csv(csv_path, index=False)
    logging.info(f"Saved {len(final_scores)} rows to {csv_path}")

if __name__ == "__main__":
    main()
