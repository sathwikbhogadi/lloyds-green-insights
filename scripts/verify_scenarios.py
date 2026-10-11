import json, sqlite3, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd

DB = ROOT / "artifacts/results.db"
c = sqlite3.connect(DB)

print("=== F. ONE EXAMPLE CUSTOMER PER JUDGE SCENARIO ===")
sc = pd.read_csv(ROOT / "data/generated/scenario_catalog.csv")
opp = pd.read_sql("SELECT customer_id, product_id, status, action, needs_human_review, "
                  "rule_out_codes, data_quality_codes, emissions_status FROM opportunities", c)
for name, g in sc.groupby("scenario"):
    cid = g.customer_id.iloc[0]
    print(f"\n--- {name}: {cid}")
    print(opp[opp.customer_id == cid].drop(columns="customer_id").to_string(index=False))