import json, sqlite3, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # so `engine` imports when run as python scripts/verify_results.py
sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252 (no −, CO₂)
import pandas as pd

DB = ROOT / "artifacts/results.db"
c = sqlite3.connect(DB)
def q(label, sql):
    print(f"\n{label}\n  {c.execute(sql).fetchall()}")

print("=== A. TABLES AND COLUMNS ===")
for t in ["recommendations", "opportunities", "run_meta"]:
    cols = [r[1] for r in c.execute(f"PRAGMA table_info({t})")]
    print(f"{t}: {cols}")

print("\n=== B. COUNTS ===")
q("Customers in recommendations (expect 20000):",
  "SELECT COUNT(DISTINCT customer_id) FROM recommendations")
q("Opportunity rows (expect 80000):", "SELECT COUNT(*) FROM opportunities")
q("Status counts per product:",
  "SELECT product_id, status, COUNT(*) FROM opportunities GROUP BY 1,2 ORDER BY 1,2")

print("\n=== C. SAFETY CHECKS (all must be 0) ===")
HR = "needs_human_review IN (1,'1','True','true')"
ACT = "(action IS NOT NULL AND action != '')"
q("RULED_OUT with an action:", f"SELECT COUNT(*) FROM opportunities WHERE status='RULED_OUT' AND {ACT}")
q("Human-review rows with an action:", f"SELECT COUNT(*) FROM opportunities WHERE {HR} AND {ACT}")
q("RULED_OUT with emissions value:", "SELECT COUNT(*) FROM opportunities WHERE status='RULED_OUT' AND emissions_kg_co2e IS NOT NULL")
q("RECOMMENDED missing propensity/confidence:", "SELECT COUNT(*) FROM opportunities WHERE status='RECOMMENDED' AND (propensity IS NULL OR confidence IS NULL)")
q("NOT_RECOMMENDED or INSUFFICIENT_DATA with an action:", f"SELECT COUNT(*) FROM opportunities WHERE status IN ('NOT_RECOMMENDED','INSUFFICIENT_DATA') AND {ACT}")
q("Human-review rows that are NOT GP01 (expect 0):", f"SELECT COUNT(*) FROM opportunities WHERE {HR} AND product_id != 'GP01'")

print("\n=== D. RUN_META (must include CONFIDENCE_MIN and thresholds) ===")
for k, v in c.execute("SELECT key, value FROM run_meta"):
    print(f"  {k}: {str(v)[:200]}")

print("\n=== E. recommend(customer_id) SPEED AND OUTPUT ===")
from engine.recommender import recommend
t = time.time(); r = recommend("C10000"); print(f"  first call:  {time.time()-t:.2f}s")
t = time.time(); r = recommend("C10001"); print(f"  second call: {time.time()-t:.3f}s")
print(r.model_dump_json(indent=1)[:1500])

print("\n=== F. ONE EXAMPLE CUSTOMER PER JUDGE SCENARIO ===")
sc = pd.read_csv(ROOT / "data/generated/scenario_catalog.csv")
opp = pd.read_sql("SELECT customer_id, product_id, status, action, needs_human_review, "
                  "rule_out_codes, data_quality_codes, emissions_status FROM opportunities", c)
for name, g in sc.groupby("scenario"):
    cid = g.customer_id.iloc[0]
    print(f"\n--- {name}: {cid}")
    print(opp[opp.customer_id == cid].drop(columns="customer_id").to_string(index=False))