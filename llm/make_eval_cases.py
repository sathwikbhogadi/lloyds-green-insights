"""
Generate extra LLM eval cases (16-40) from REAL recommendations, to add to the 15 hand-written ones.

Customers come from the judge-scenario catalogue and the validation split only (test stays untouched).
Expected behaviour is derived from the contract's status rules, not from any wording:
  must_show                     = RECOMMENDED products
  must_not_show                 = RULED_OUT / INSUFFICIENT_DATA / NOT_RECOMMENDED products (never offered)
  must_have_caveats             = shown products that carry data-quality codes or need human review
  must_have_human_review_caveat = shown products flagged for human review

Run (after python run_all.py):  python -m llm.make_eval_cases
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import config as C
from contracts.schema import Status
from engine.recommender import recommend

OUT = Path(__file__).resolve().parent / "eval_cases"
FIXED_TIME = "2026-10-11T00:00:00"
PER_SCENARIO = 2                      # 10 scenarios x 2 = 20 customers
EXTRA_RECOMMENDED = 5                 # + 5 customers with a recommended product (one per product, round-robin)


def expected_for(rec) -> dict:
    shown = [o for o in rec.opportunities if o.status == Status.RECOMMENDED]
    return {
        "must_show": [o.opportunity.value for o in shown],
        "must_not_show": [o.opportunity.value for o in rec.opportunities if o.status != Status.RECOMMENDED],
        "must_have_caveats": [o.opportunity.value for o in shown if o.data_quality_codes or o.needs_human_review],
        "must_have_human_review_caveat": [o.opportunity.value for o in shown if o.needs_human_review],
    }


def main():
    sc = pd.read_csv(C.GENERATED_DIR / "scenario_catalog.csv")
    sc = sc[sc["split"] == "val"].sort_values(["scenario", "customer_id"])
    picks: list[tuple[str, str]] = []
    for name, g in sc.groupby("scenario"):                 # distinct customers across scenarios
        fresh = [cid for cid in g["customer_id"] if cid not in {c for _, c in picks}][:PER_SCENARIO]
        picks += [(name, cid) for cid in fresh]

    scores = pd.read_csv(C.ROOT / "artifacts" / "propensity_scores.csv", usecols=["customer_id", "product_id", "split"])
    val_ids = sorted(scores.loc[scores["split"] == "val", "customer_id"].unique())
    used = {cid for _, cid in picks}
    wanted = ["GP01", "GP02", "GP03", "GP04", "GP01"]
    for cid in val_ids:
        if len(wanted) == 0:
            break
        if cid in used:
            continue
        rec = recommend(cid)
        rec_ids = [o.product_id for o in rec.opportunities if o.status == Status.RECOMMENDED]
        if wanted[0] in rec_ids:
            picks.append((f"RECOMMENDED_{wanted.pop(0)}", cid))
            used.add(cid)

    for old in OUT.glob("[1-9][0-9]_real_*.json"):
        old.unlink()
    for i, (name, cid) in enumerate(picks, start=16):
        rec = recommend(cid)
        data = json.loads(rec.model_dump_json())
        data["generated_at"] = FIXED_TIME
        case = {"_description": f"Real recommendation for {cid} (scenario {name}, validation split); expected "
                                f"behaviour derived from status rules", "recommendation": data,
                "expected": expected_for(rec)}
        path = OUT / f"{i:02d}_real_{name.lower()}_{cid}.json"
        path.write_text(json.dumps(case, indent=2), encoding="utf-8")
    print(f"Wrote {len(picks)} real-data eval cases (16-{15 + len(picks)}) to {OUT}")


if __name__ == "__main__":
    from llm.make_eval_cases import main as _main
    _main()
