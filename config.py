"""
Shared configuration for the whole project.

Everyone imports from here so dates, paths and the random seed are the same
in every script. Change a value here, never hard-code it elsewhere.
"""
from datetime import date
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"      # hand-written, version-controlled
GENERATED_DIR = DATA_DIR / "generated"      # produced by generate_synthetic.py
PRIVATE_DIR = GENERATED_DIR / "_private"    # hidden ground truth: NEVER use as features

# ---------- Reproducibility ----------
SEED = 42
N_CUSTOMERS = 20000   # use --n 2000 while developing

# ---------- Time windows ----------
# Feature window: 12 months of history ending at the cutoff date.
HISTORY_START = date(2025, 4, 1)
CUTOFF_DATE = date(2026, 3, 31)            # last date covered by input data
# Outcome window: "take-up" = product adopted within 6 months AFTER the cutoff.
OUTCOME_MONTHS = 6
OUTCOME_END = date(2026, 9, 30)

# ---------- Products ----------
REQUIRED_PRODUCTS = {
    "GP01": "EV_FINANCE",
    "GP02": "GREEN_HOME",
    "GP03": "SOLAR_FINANCE",
    "GP04": "PAPERLESS",
}

# Optional products (built and reported separately; never change the required products' results)
OPTIONAL_PRODUCTS = {
    "GP05": "GREEN_INVESTMENTS",
    "GP06": "GREEN_LOANS",
}

# ---------- Splits (customer-level) ----------
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# ---------- Transaction categories (FR2) ----------
CATEGORIES = [
    "Fuel", "Electricity", "Gas", "Public Transport",
    "Home Improvement", "Automotive", "Utilities", "Other",
]
