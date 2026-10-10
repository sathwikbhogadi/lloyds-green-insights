import pandas as pd
import numpy as np

def calculate_agreement(prob_lgbm: pd.Series, prob_lr: pd.Series) -> pd.Series:
    """
    Calculates how well the LightGBM and Logistic Regression models agree.
    1.0 = identical probability, 0.0 = total disagreement (e.g. 1.0 vs 0.0).
    """
    # Absolute difference between the two probabilities
    diff = np.abs(prob_lgbm - prob_lr)
    # 1.0 means perfect agreement, 0.0 means complete disagreement
    agreement = 1.0 - diff
    return agreement

def calculate_completeness(features_df: pd.DataFrame) -> pd.Series:
    """
    Penalizes the confidence score for missing or thin data.
    Starts at 1.0, deducts penalties based on flags.
    """
    completeness = pd.Series(1.0, index=features_df.index)
    
    # Penalties (can be tuned based on business logic)
    penalty_energy = 0.2
    penalty_mileage = 0.2
    penalty_thin_history = 0.3
    
    if "flag_missing_energy" in features_df.columns:
        completeness -= features_df["flag_missing_energy"] * penalty_energy
        
    if "flag_missing_mileage" in features_df.columns:
        completeness -= features_df["flag_missing_mileage"] * penalty_mileage
        
    if "flag_thin_history" in features_df.columns:
        completeness -= features_df["flag_thin_history"] * penalty_thin_history
        
    # Ensure it doesn't drop below 0
    return completeness.clip(lower=0.0)

def compute_confidence(prob_lgbm: pd.Series, prob_lr: pd.Series, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the final confidence metric required by Sathwik's API.
    Confidence = (0.5 * agreement) + (0.5 * completeness)
    
    Returns a DataFrame with the components and final confidence score.
    """
    agreement = calculate_agreement(prob_lgbm, prob_lr)
    completeness = calculate_completeness(features_df)
    
    final_confidence = (0.5 * agreement) + (0.5 * completeness)
    
    return pd.DataFrame({
        "confidence": final_confidence,
        "agreement": agreement,
        "completeness": completeness
    })
