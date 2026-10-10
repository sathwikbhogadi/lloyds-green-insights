"""
Stand-in for P1's pipeline/features.py: builds artifacts/features.csv exactly as
specified in models/features_spec.md, so propensity work is not blocked.

Transaction categories come from the categoriser's predictions
(artifacts/txn_categories_pred.csv, run `python -m models.txn_classifier` first).
`--categories true` uses the ground-truth labels instead: for debugging only, never
for reported numbers.

Run:  python -m models.features_standin
      python -m models.features_standin --data data/generated_small --categories true   (debug)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

ARTIFACTS = C.ROOT / "artifacts"
CUTOFF = pd.Timestamp(C.CUTOFF_DATE)
HISTORY_START = pd.Timestamp(C.HISTORY_START)

COLUMNS = [
    "customer_id", "age", "income_band_ord", "home_owner", "region", "tenure_months", "months_observed",
    "sustainability_pref_ord", "digital_usage_ord",
    "spend_fuel_12m", "spend_electricity_12m", "spend_gas_12m", "spend_public_transport_12m",
    "spend_home_improvement_12m", "spend_automotive_12m", "spend_utilities_12m", "fuel_txn_count_12m",
    "has_vehicle", "fuel_type", "vehicle_age", "annual_mileage",
    "has_vehicle_loan", "has_mortgage", "has_investments", "n_products", "holds_gp01", "holds_gp02", "holds_gp03",
    "elec_kwh_12m", "gas_kwh_12m", "energy_months_observed",
    "paper_statements_last_month", "paper_statements_12m", "digital_txn_mean", "branch_visits_mean",
    "flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history",
    "flag_missing_demographics", "flag_conflict_ev_fuel", "has_solar_pv",
]
SPEND_CATS = {"Fuel": "fuel", "Electricity": "electricity", "Gas": "gas", "Public Transport": "public_transport",
              "Home Improvement": "home_improvement", "Automotive": "automotive", "Utilities": "utilities"}
INCOME_ORD = {"<20k": 0, "20-35k": 1, "35-50k": 2, "50-75k": 3, "75-100k": 4, "100k+": 5}
LMH_ORD = {"low": 0, "medium": 1, "high": 2}
CONFLICT_FUEL_GBP = 50


def months_between(start: pd.Series, end: pd.Timestamp) -> pd.Series:
    """Whole calendar months from start to end (same month -> 0)."""
    return (end.year - start.dt.year) * 12 + (end.month - start.dt.month)


def before_cutoff(df: pd.DataFrame, dates: pd.Series, name: str) -> pd.DataFrame:
    """Keep only rows dated <= cutoff; warn loudly if anything was dropped."""
    keep = (dates <= CUTOFF).to_numpy()
    if not keep.all():
        print(f"WARNING: ignored {int((~keep).sum())} {name} rows dated after {C.CUTOFF_DATE}")
    return df[keep]


def customers(data: Path) -> pd.DataFrame:
    c = pd.read_csv(data / "customers.csv", parse_dates=["customer_since"])
    regions = pd.read_csv(data / "postcode_regions.csv")
    out = pd.DataFrame({"customer_id": c["customer_id"], "age": c["age"].astype(float)})
    out["income_band_ord"] = c["income_band"].map(INCOME_ORD).astype(float)
    out["home_owner"] = c["home_owner"].astype(bool).astype(int)
    area = c["postcode"].str.extract(r"^([A-Z]+)", expand=False)
    out["region"] = area.map(regions.set_index("postcode_area")["region"])
    out["tenure_months"] = months_between(c["customer_since"], CUTOFF).clip(lower=0).astype(int)
    start = c["customer_since"].where(c["customer_since"] > HISTORY_START, HISTORY_START)
    out["months_observed"] = (months_between(start, CUTOFF) + 1).clip(1, 12).astype(int)
    out["sustainability_pref_ord"] = c["sustainability_preference"].map(LMH_ORD).astype(float)
    out["digital_usage_ord"] = c["digital_usage"].map(LMH_ORD)
    out["_missing_income"] = c["income_band"].isna()
    if "has_solar_pv" in c:
        out["has_solar_pv"] = c["has_solar_pv"].astype(bool).astype(int)
    else:
        print("WARNING: customers.csv has no has_solar_pv column (old generator) -> written as NaN")
        out["has_solar_pv"] = np.nan
    return out


def spend(data: Path, categories: str, months_obs: pd.Series) -> pd.DataFrame:
    tx = pd.read_csv(data / "transactions.csv",
                     usecols=["transaction_id", "customer_id", "date", "amount", "debit_credit"])
    tx = before_cutoff(tx, pd.to_datetime(tx["date"]), "transactions")
    if categories == "true":
        cat = pd.read_csv(data / "labels_transaction_category.csv")
    else:
        pred = ARTIFACTS / "txn_categories_pred.csv"
        if not pred.exists():
            raise SystemExit(f"{pred} not found: run `python -m models.txn_classifier --data {data}` first")
        cat = pd.read_csv(pred, usecols=["transaction_id", "predicted_category"])
        cat = cat.rename(columns={"predicted_category": "category"})
    tx = tx.merge(cat, on="transaction_id", how="left")
    assert tx["category"].notna().all(), "transactions without a category"
    tx = tx[tx["category"].isin(SPEND_CATS)]                       # Other ignored (incl. salary credits)
    tx["signed"] = np.where(tx["debit_credit"] == "D", tx["amount"], -tx["amount"])
    net = tx.pivot_table(index="customer_id", columns="category", values="signed", aggfunc="sum", fill_value=0)
    net = net.reindex(columns=list(SPEND_CATS), fill_value=0).reindex(months_obs.index, fill_value=0)
    scale = 12 / months_obs
    out = pd.DataFrame(index=months_obs.index)
    for cat_name, short in SPEND_CATS.items():
        out[f"spend_{short}_12m"] = (net[cat_name] * scale).clip(lower=0).round(2)
    fuel_n = tx[(tx["category"] == "Fuel") & (tx["debit_credit"] == "D")].groupby("customer_id").size()
    out["fuel_txn_count_12m"] = (fuel_n.reindex(months_obs.index, fill_value=0) * scale).round(2)
    return out


def vehicles(data: Path, ids: pd.Index) -> pd.DataFrame:
    v = pd.read_csv(data / "vehicles.csv").set_index("customer_id")
    assert v.index.is_unique, "more than one vehicle per customer"
    out = pd.DataFrame(index=ids)
    out["has_vehicle"] = ids.isin(v.index).astype(int)
    out["fuel_type"] = v["fuel_type"].reindex(ids).fillna("none")
    out["vehicle_age"] = v["vehicle_age"].reindex(ids).astype(float)
    out["annual_mileage"] = v["annual_mileage"].reindex(ids).astype(float)
    return out


def products(data: Path, ids: pd.Index) -> pd.DataFrame:
    p = pd.read_csv(data / "products.csv", parse_dates=["start_date"])
    p = p[(p["status"] == "active") & (p["start_date"] <= CUTOFF)]
    out = pd.DataFrame(index=ids)
    has = lambda mask: ids.isin(p.loc[mask, "customer_id"]).astype(int)  # noqa: E731
    out["has_vehicle_loan"] = has(p["product"] == "VEHICLE_LOAN")
    out["has_mortgage"] = has(p["product"] == "MORTGAGE")
    out["has_investments"] = has(p["product"] == "INVESTMENTS")
    out["n_products"] = p.groupby("customer_id").size().reindex(ids, fill_value=0).astype(int)
    for gp in ("GP01", "GP02", "GP03"):
        out[f"holds_{gp.lower()}"] = has(p["product"].str.startswith(gp))
    return out


def energy(data: Path, ids: pd.Index) -> pd.DataFrame:
    e = pd.read_csv(data / "energy_usage.csv", parse_dates=["month"])
    e = before_cutoff(e, e["month"], "energy_usage")
    g = e.groupby("customer_id")
    n = g["electricity_kwh"].count().reindex(ids, fill_value=0)
    out = pd.DataFrame(index=ids)
    out["elec_kwh_12m"] = (g["electricity_kwh"].sum().reindex(ids) / n.replace(0, np.nan) * 12).round(1)
    out["gas_kwh_12m"] = (g["gas_kwh"].sum().reindex(ids) / n.replace(0, np.nan) * 12).round(1)
    out["energy_months_observed"] = n.astype(int)
    return out


def digital(data: Path, ids: pd.Index) -> pd.DataFrame:
    d = pd.read_csv(data / "digital_usage.csv", parse_dates=["month"])
    d = before_cutoff(d, d["month"], "digital_usage")
    g = d.groupby("customer_id")
    last = d.sort_values("month").groupby("customer_id").tail(1).set_index("customer_id")
    out = pd.DataFrame(index=ids)
    out["paper_statements_last_month"] = last["paper_statements"].reindex(ids).astype(float)
    out["paper_statements_12m"] = (g["paper_statements"].sum() / g.size() * 12).reindex(ids).round(2)
    out["digital_txn_mean"] = g["digital_transactions"].mean().reindex(ids).round(3)
    out["branch_visits_mean"] = g["branch_visits"].mean().reindex(ids).round(3)
    return out


def build(data: Path, categories: str = "predicted") -> pd.DataFrame:
    cust = customers(data).set_index("customer_id")
    ids = cust.index
    f = cust.join([spend(data, categories, cust["months_observed"]), vehicles(data, ids),
                   products(data, ids), energy(data, ids), digital(data, ids)])
    f["flag_missing_energy"] = (f["energy_months_observed"] == 0).astype(int)
    f["flag_missing_mileage"] = ((f["has_vehicle"] == 1) & f["annual_mileage"].isna()).astype(int)
    f["flag_missing_pref"] = f["sustainability_pref_ord"].isna().astype(int)
    f["flag_thin_history"] = (f["months_observed"] <= 3).astype(int)
    f["flag_missing_demographics"] = (f["age"].isna() | f["_missing_income"]).astype(int)
    f["flag_conflict_ev_fuel"] = ((f["fuel_type"] == "electric") &
                                  (f["spend_fuel_12m"] >= CONFLICT_FUEL_GBP)).astype(int)
    f = f.reset_index()[COLUMNS]
    assert f["customer_id"].is_unique and len(f) == len(ids)
    return f


def sanity(f: pd.DataFrame) -> list[tuple[str, bool, str]]:
    ice = f["fuel_type"].isin(["petrol", "diesel", "hybrid"])
    ev = f["fuel_type"] == "electric"
    ice_fuel = (f.loc[ice, "spend_fuel_12m"] > 0).mean()
    ev_low = (f.loc[ev, "spend_fuel_12m"] < CONFLICT_FUEL_GBP).mean()
    no_energy_nan = f.loc[f["flag_missing_energy"] == 1, "elec_kwh_12m"].isna().all()
    holds = [int(f[c].sum()) for c in ("holds_gp01", "holds_gp02", "holds_gp03")]
    return [
        ("ICE owners with fuel spend > 0", ice_fuel >= 0.95, f"{ice_fuel:.1%}"),
        ("EV owners with fuel spend < GBP 50 (rest = conflict)", ev_low > 0.5,
         f"{ev_low:.1%} (conflict flagged: {int(f['flag_conflict_ev_fuel'].sum())} of {int(ev.sum())})"),
        ("missing energy -> NaN kWh (never 0)", bool(no_energy_nan), f"{int(f['flag_missing_energy'].sum())} customers"),
        ("holds_gp01/02/03 > 0", all(h > 0 for h in holds), str(holds)),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "features.csv")
    ap.add_argument("--categories", choices=["predicted", "true"], default="predicted",
                    help="'true' = ground-truth labels, debugging only")
    args = ap.parse_args()
    t0 = time.time()
    f = build(args.data, args.categories)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(args.out, index=False)

    print(f"\n=== Features stand-in: summary ===")
    print(f"{len(f):,} customers x {len(f.columns)} columns from {args.data} "
          f"(categories: {args.categories}) -> {args.out} in {time.time() - t0:.0f}s")
    miss = f.isna().mean()
    print("Missing values: " + ", ".join(f"{c} {v:.1%}" for c, v in miss[miss > 0].items()))
    print("Flags: " + ", ".join(f"{c} {int(f[c].sum())}" for c in COLUMNS if c.startswith("flag_")))
    checks = sanity(f)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    assert all(ok for _, ok, _ in checks), "sanity check failed"


if __name__ == "__main__":
    main()
