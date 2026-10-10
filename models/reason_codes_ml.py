"""
Reason codes + evidence from the propensity models (FR3 / FR7).

A reason code is emitted for a customer and product only if ALL of these hold:
  1. the code is on the product's fixed allowed list (ALLOWED),
  2. the LightGBM contribution (pred_contrib, log-odds) of the code's features is positive for this customer,
  3. the code's condition holds, with thresholds from TRAIN-customer percentiles (fixed: 75th / 25th).
The top 3 codes by contribution are kept. Each code gets a contracts.schema.Evidence item; each
data-quality code gets one too (value empty when the data is missing).

HOME_OWNER is never emitted here: home ownership is not a model input (GP02/GP03 are only scored for
homeowners), so it is an eligibility fact shown via the rules gate, not an ML reason.

Run:  python -m models.reason_codes_ml        (fits percentiles on train, writes a coverage report)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from contracts.reason_codes import DATA_QUALITY_CODES, REASON_CODES
from contracts.schema import Evidence

PERCENTILES_JSON = C.ROOT / "artifacts" / "models" / "percentiles.json"
PERIOD = (C.HISTORY_START.isoformat(), C.CUTOFF_DATE.isoformat())
TOP_K = 3

ALLOWED = {
    "GP01": ["HIGH_FUEL_SPEND", "HIGH_ANNUAL_MILEAGE", "EXISTING_VEHICLE", "EXISTING_VEHICLE_LOAN",
             "OLDER_VEHICLE", "SUSTAINABILITY_PREFERENCE"],
    "GP02": ["EXISTING_MORTGAGE", "HIGH_ELECTRICITY_USE", "HIGH_GAS_USE", "HIGH_ENERGY_SPEND",
             "HOME_IMPROVEMENT_ACTIVITY", "SUSTAINABILITY_PREFERENCE"],
    "GP03": ["EXISTING_MORTGAGE", "HIGH_ELECTRICITY_USE", "HIGH_ENERGY_SPEND", "GOOD_SOLAR_REGION",
             "SUSTAINABILITY_PREFERENCE"],
    "GP04": ["PAPER_STATEMENTS", "HIGH_DIGITAL_ACTIVITY", "LOW_BRANCH_USE", "SUSTAINABILITY_PREFERENCE"],
}

ENERGY_SPEND = ["spend_electricity_12m", "spend_gas_12m", "spend_utilities_12m"]
# code -> features whose contributions count, evidence feature, unit, source table
CODES = {
    "HIGH_FUEL_SPEND": (["spend_fuel_12m", "fuel_txn_count_12m"], "spend_fuel_12m", "GBP/year", "transactions"),
    "HIGH_ANNUAL_MILEAGE": (["annual_mileage"], "annual_mileage", "miles/year", "vehicles"),
    "EXISTING_VEHICLE": (["has_vehicle", "fuel_type"], "fuel_type", None, "vehicles"),
    "EXISTING_VEHICLE_LOAN": (["has_vehicle_loan"], "has_vehicle_loan", None, "products"),
    "OLDER_VEHICLE": (["vehicle_age"], "vehicle_age", "years", "vehicles"),
    "EXISTING_MORTGAGE": (["has_mortgage"], "has_mortgage", None, "products"),
    "HIGH_ELECTRICITY_USE": (["elec_kwh_12m"], "elec_kwh_12m", "kWh/year", "energy_usage"),
    "HIGH_GAS_USE": (["gas_kwh_12m"], "gas_kwh_12m", "kWh/year", "energy_usage"),
    "HIGH_ENERGY_SPEND": (ENERGY_SPEND, "energy_spend_12m", "GBP/year", "transactions"),
    "HOME_IMPROVEMENT_ACTIVITY": (["spend_home_improvement_12m"], "spend_home_improvement_12m", "GBP/year",
                                  "transactions"),
    "GOOD_SOLAR_REGION": (["region"], "region", None, "customers"),
    "PAPER_STATEMENTS": (["paper_statements_last_month", "paper_statements_12m"], "paper_statements_last_month",
                         "statements/month", "digital_usage"),
    "HIGH_DIGITAL_ACTIVITY": (["digital_txn_mean", "digital_usage_ord"], "digital_txn_mean",
                              "transactions/month", "digital_usage"),
    "LOW_BRANCH_USE": (["branch_visits_mean"], "branch_visits_mean", "visits/month", "digital_usage"),
    "SUSTAINABILITY_PREFERENCE": (["sustainability_pref_ord"], "sustainability_preference", None, "customers"),
}
HIGH_Q = {"HIGH_FUEL_SPEND": "spend_fuel_12m", "HIGH_ANNUAL_MILEAGE": "annual_mileage",
          "HIGH_ELECTRICITY_USE": "elec_kwh_12m", "HIGH_GAS_USE": "gas_kwh_12m",
          "HIGH_ENERGY_SPEND": "energy_spend_12m", "HOME_IMPROVEMENT_ACTIVITY": "spend_home_improvement_12m",
          "HIGH_DIGITAL_ACTIVITY": "digital_txn_mean"}
LOW_Q = {"LOW_BRANCH_USE": "branch_visits_mean"}
# data-quality code -> evidence feature, unit, source table
DQ_EVIDENCE = {
    "MISSING_ENERGY_DATA": ("elec_kwh_12m", None, "energy_usage"),
    "MISSING_MILEAGE": ("annual_mileage", None, "vehicles"),
    "MISSING_SUSTAINABILITY_PREFERENCE": ("sustainability_preference", None, "customers"),
    "THIN_TRANSACTION_HISTORY": ("months_observed", "months", "transactions"),
    "CONFLICT_EV_WITH_FUEL_SPEND": ("spend_fuel_12m", "GBP/year", "transactions"),
    "MISSING_DEMOGRAPHICS": ("age_or_income_band", None, "customers"),
}
PREF_NAME = {0: "low", 1: "medium", 2: "high"}
assert all(set(v) <= set(REASON_CODES) for v in ALLOWED.values())
assert "HOME_OWNER" not in {c for v in ALLOWED.values() for c in v}


def _solar_top_third() -> list[str]:
    a = pd.read_csv(C.REFERENCE_DIR / "carbon_assumptions.csv")
    a = a[a["key"].str.startswith("solar_yield_")].sort_values("value", ascending=False)
    n = math.ceil(len(a) / 3)
    return a["key"].str.replace("solar_yield_", "", regex=False).head(n).tolist()


def with_derived(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["energy_spend_12m"] = f[ENERGY_SPEND].sum(axis=1)
    return f


# =============================================================================
# Percentiles (train customers only)
# =============================================================================
def fit_percentiles(features: pd.DataFrame, splits: pd.DataFrame) -> dict:
    train_ids = set(splits.loc[splits["split"] == "train", "customer_id"])
    t = with_derived(features[features["customer_id"].isin(train_ids)])
    cols = sorted(set(HIGH_Q.values()) | set(LOW_Q.values()))
    return {
        "fitted_on": "train-split customers", "n_train_rows": int(len(t)),
        "p75": {c: float(t[c].quantile(0.75)) for c in cols},
        "p25": {c: float(t[c].quantile(0.25)) for c in cols},
        "sorted": {c: np.sort(t[c].dropna().to_numpy()).round(4).tolist() for c in cols},
        "solar_top_third_regions": _solar_top_third(),
    }


def load_percentiles(path: Path = PERCENTILES_JSON) -> dict:
    pct = json.loads(Path(path).read_text())
    pct["_sorted_np"] = {c: np.asarray(v) for c, v in pct["sorted"].items()}
    return pct


# =============================================================================
# Conditions, codes, evidence
# =============================================================================
def conditions(f: pd.DataFrame, pct: dict) -> pd.DataFrame:
    """Boolean frame: does each code's condition hold for each row?"""
    f = with_derived(f)
    c = pd.DataFrame(index=f.index)
    for code, col in HIGH_Q.items():
        c[code] = f[col].ge(pct["p75"][col]) & f[col].notna()
    for code, col in LOW_Q.items():
        c[code] = f[col].le(pct["p25"][col]) & f[col].notna()
    c["EXISTING_VEHICLE"] = f["has_vehicle"].eq(1) & f["fuel_type"].isin(["petrol", "diesel", "hybrid"])
    c["EXISTING_VEHICLE_LOAN"] = f["has_vehicle_loan"].eq(1)
    c["OLDER_VEHICLE"] = f["vehicle_age"].ge(8)
    c["EXISTING_MORTGAGE"] = f["has_mortgage"].eq(1)
    c["GOOD_SOLAR_REGION"] = f["region"].isin(pct["solar_top_third_regions"])
    c["PAPER_STATEMENTS"] = f["paper_statements_last_month"].gt(0)
    c["SUSTAINABILITY_PREFERENCE"] = f["sustainability_pref_ord"].eq(2)
    return c.fillna(False).astype(bool)


def code_contributions(contrib: np.ndarray, feature_names: list[str], product: str) -> pd.DataFrame:
    """Sum of LightGBM contributions over each allowed code's features (only features the model uses)."""
    idx = {name: i for i, name in enumerate(feature_names)}
    out = {}
    for code in ALLOWED[product]:
        cols = [idx[x] for x in CODES[code][0] if x in idx]
        out[code] = contrib[:, cols].sum(axis=1) if cols else np.zeros(len(contrib))
    return pd.DataFrame(out)


def select_codes(contrib_codes: pd.DataFrame, cond: pd.DataFrame, product: str) -> list[list[str]]:
    allowed = ALLOWED[product]
    c = contrib_codes[allowed].to_numpy()
    ok = (c > 0) & cond[allowed].to_numpy()
    c = np.where(ok, c, -np.inf)
    order = np.argsort(-c, axis=1, kind="mergesort")[:, :TOP_K]
    return [[allowed[j] for j in row if np.isfinite(c[i, j])] for i, row in enumerate(order)]


def _top_share(value: float, sorted_ref: np.ndarray) -> int:
    below = np.searchsorted(sorted_ref, value, side="left") / len(sorted_ref)
    return max(1, int(math.ceil((1 - below) * 100)))


def _bottom_share(value: float, sorted_ref: np.ndarray) -> int:
    at_or_below = np.searchsorted(sorted_ref, value, side="right") / len(sorted_ref)
    return max(1, int(math.ceil(at_or_below * 100)))


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 2)


def evidence_for(row: pd.Series, codes: list[str], dq_codes: list[str], pct: dict) -> list[dict]:
    """Evidence items (validated against contracts.schema.Evidence) for one customer and product."""
    srt, items = pct["_sorted_np"], []
    for code in codes:
        _, feat, unit, source = CODES[code]
        comparison, value = None, None
        if code in HIGH_Q:
            value = _num(row[feat])
            comparison = f"top {_top_share(value, srt[feat])}% of customers"
        elif code in LOW_Q:
            value = _num(row[feat])
            comparison = f"bottom {_bottom_share(value, srt[feat])}% of customers"
        elif code == "EXISTING_VEHICLE":
            value = str(row["fuel_type"])
        elif code == "OLDER_VEHICLE":
            value, comparison = _num(row["vehicle_age"]), "8 or more years old"
        elif code == "GOOD_SOLAR_REGION":
            value, comparison = str(row["region"]), "top third of UK regions for solar yield (PVGIS)"
        elif code == "PAPER_STATEMENTS":
            value = _num(row[feat])
        elif code == "SUSTAINABILITY_PREFERENCE":
            value = PREF_NAME.get(row["sustainability_pref_ord"])
        else:                                  # holdings: has_vehicle_loan, has_mortgage
            value = "yes"
        items.append(Evidence(code=code, feature=feat, value=value, unit=unit, comparison=comparison,
                              source_table=source, period_start=PERIOD[0], period_end=PERIOD[1]))
    for code in dq_codes:
        feat, unit, source = DQ_EVIDENCE[code]
        value = None
        if code == "THIN_TRANSACTION_HISTORY":
            value = _num(row["months_observed"])
        elif code == "CONFLICT_EV_WITH_FUEL_SPEND":
            value = _num(row["spend_fuel_12m"])
        items.append(Evidence(code=code, feature=feat, value=value, unit=unit, comparison=None,
                              source_table=source, period_start=PERIOD[0], period_end=PERIOD[1]))
    return [json.loads(e.model_dump_json()) for e in items]


# =============================================================================
# Main: fit percentiles; coverage report (after models.predict has written the scores)
# =============================================================================
def eligible_by_rules(f: pd.DataFrame, product: str) -> pd.Series:
    """Replica of the rules-gate rule-outs (for reporting only; P3's rules gate is the source of truth).
    GP01: EV owner without fuel spend, or holds GP01. GP02: not a homeowner, or holds GP02.
    GP03: not a homeowner, has solar PV, or holds GP03. GP04: already paperless (no paper statements last month)."""
    ev_no_fuel = f["fuel_type"].eq("electric") & f["flag_conflict_ev_fuel"].eq(0)
    out = {
        "GP01": ~(ev_no_fuel | f["holds_gp01"].eq(1)),
        "GP02": f["home_owner"].eq(1) & f["holds_gp02"].eq(0),
        "GP03": f["home_owner"].eq(1) & f["has_solar_pv"].eq(0) & f["holds_gp03"].eq(0),
        "GP04": f["paper_statements_last_month"].fillna(0).gt(0),
    }[product]
    return out.fillna(False).astype(bool)


def _coverage_rows(s: pd.DataFrame, mask_by_product: dict) -> list[str]:
    rows = []
    for p in ALLOWED:
        g = s[(s["product_id"] == p) & mask_by_product[p]]
        top = g[g["propensity"] >= g["propensity"].quantile(0.8)]
        codes = top["reason_codes"].map(json.loads)
        share = codes.map(bool).mean()
        common = pd.Series([c for cs in codes for c in cs]).value_counts().head(3)
        rows.append(f"| {p} | {len(ALLOWED[p])} | {len(g):,} | {len(top):,} | {share:.1%} | "
                    + ", ".join(f"{k} ({v / len(top):.0%})" for k, v in common.items()) + " |")
    return rows


def coverage_report(scores_csv: Path, out_md: Path, features_csv: Path):
    s = pd.read_csv(scores_csv)
    f = pd.read_csv(features_csv).set_index("customer_id")
    eligible = {p: s["customer_id"].map(eligible_by_rules(f, p)).fillna(False).astype(bool).to_numpy()
                for p in ALLOWED}
    everyone = {p: pd.Series(True, index=s.index).to_numpy() for p in ALLOWED}
    head = ["| product | allowed codes | customers | top-20% customers | with >= 1 code | most common codes |",
            "|---|---|---|---|---|---|"]
    lines = ["# Reason codes - coverage", "",
             "Reason codes come from LightGBM per-customer contributions (`pred_contrib`). A code is shown only if "
             "it is on the product's allowed list, its features push this customer's propensity **up**, and its "
             "fixed condition holds (75th / 25th percentiles of train customers; not changed after seeing results). "
             "Top 3 by contribution.", "",
             "Allowed codes: " + "; ".join(f"**{p}** " + ", ".join(c) for p, c in ALLOWED.items()) + ".", "",
             "`HOME_OWNER` is never produced by the ML: home ownership is not a model input (GP02/GP03 are only "
             "scored for homeowners), so it is an eligibility fact shown via the rules gate.", "",
             "## Coverage among eligible customers (main result)", "",
             "Eligible = not ruled out by the data (same rule-outs as the rules gate: EV owner without fuel spend; "
             "not a homeowner for GP02/GP03; existing solar for GP03; already paperless for GP04; already holds the "
             "product). Share with at least one reason code among the top 20% of eligible customers by propensity "
             "(all splits):", "", *head, *_coverage_rows(s, eligible), "",
             "Customers with no code are shown with no specific reason; the system never invents one.", "",
             "---", "",
             "<sub>Footnote - same table over **all** customers, including those the rules gate rules out (e.g. "
             "already-paperless customers dominate GP04's top 20%, so PAPER_STATEMENTS rarely appears there):</sub>",
             "", *head, *_coverage_rows(s, everyone), ""]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    ap.add_argument("--features", type=Path, default=C.ROOT / "artifacts" / "features.csv")
    args = ap.parse_args()
    pct = fit_percentiles(pd.read_csv(args.features), pd.read_csv(args.data / "splits.csv"))
    PERCENTILES_JSON.parent.mkdir(parents=True, exist_ok=True)
    PERCENTILES_JSON.write_text(json.dumps(pct))
    print(f"Fitted reason-code percentiles on {pct['n_train_rows']:,} train customers -> {PERCENTILES_JSON.name}. "
          f"75th percentiles: " + ", ".join(f"{k} {v:,.1f}" for k, v in pct["p75"].items() if k in HIGH_Q.values())
          + f". Solar top-third regions: {pct['solar_top_third_regions']}.")


if __name__ == "__main__":
    from models.reason_codes_ml import main as _main
    _main()
