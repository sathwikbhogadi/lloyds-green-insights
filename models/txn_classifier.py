import pandas as pd
import numpy as np
import argparse
import os

def classify_transactions(data_dir):
    print("Classifying transactions...")
    df = pd.read_csv(os.path.join(data_dir, "transactions.csv"), usecols=["transaction_id", "merchant_description"])
    desc = df["merchant_description"].str.lower().fillna("")
    
    # Initialize with Other
    df["predicted_category"] = "Other"
    
    # Utilities: Octopus Energy, British Gas, Council Tax (wait, Council Tax -> Other), BT Group, water, etc.
    df.loc[desc.str.contains(r"\b(octopus energy|british gas|sse\b|e\.on|edf\b|ovo\b|scottish power|bt group|water|broadband|telecom|virgin media|talktalk)\b"), "predicted_category"] = "Utilities"
    
    # Fuel: shell, bp pulse, esso, texaco, jet, recharge
    df.loc[desc.str.contains(r"\b(shell|bp\b|esso|texaco|jet\b|bp pulse|recharge|mfg|applegreen)\b"), "predicted_category"] = "Fuel"
    
    # Public Transport: tfl, trainline, uber, lime*ride, national rail, etc.
    df.loc[desc.str.contains(r"\b(tfl|trainline|uber|lime\*ride|national rail|stagecoach|arriva|first bus|gwr|lner|crosscountry)\b"), "predicted_category"] = "Public Transport"
    
    # Automotive: dvla, halfords, kwik fit, mechanic, garage (exclude 'card')
    df.loc[desc.str.contains(r"\b(dvla|halfords|kwik fit|ncp|parking|garage|auto parts|mechanic|car wash|dealership)\b"), "predicted_category"] = "Automotive"
    
    # Home Improvement: b&q, wickes, screwfix, homebase, ikea
    df.loc[desc.str.contains(r"\b(b&q|wickes|screwfix|homebase|ikea|builder|plumber|electrician)\b"), "predicted_category"] = "Home Improvement"
    
    # Electricity / Gas directly mentioned (if not caught by Utilities)
    df.loc[desc.str.contains(r"\belectricity\b") & (df["predicted_category"] == "Other"), "predicted_category"] = "Electricity"
    df.loc[desc.str.contains(r"\bgas\b") & (df["predicted_category"] == "Other"), "predicted_category"] = "Gas"
    
    # Overrides explicitly requested by P2:
    # "COUNCIL TAX to Utilities (should be Other)"
    df.loc[desc.str.contains(r"\bcouncil tax\b"), "predicted_category"] = "Other"
    
    os.makedirs("artifacts", exist_ok=True)
    out_path = "artifacts/txn_categories_pred.csv"
    df[["transaction_id", "predicted_category"]].to_csv(out_path, index=False)
    print(f"Saved {out_path} with {len(df)} rows.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/generated")
    args = parser.parse_args()
    classify_transactions(args.data)
