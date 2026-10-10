"""
engine.recommender — assemble one CustomerRecommendation per customer (FR5/FR6).

Pipeline per customer:
  facts -> rules_gate (FR7, never overridden) -> carbon impact -> ML score? ->
  CustomerRecommendation (frozen contract)

Status logic:
  - gate RULED_OUT        -> Status.RULED_OUT   (codes from gate; no action)
  - gate passes, no scorer-> Status.INSUFFICIENT_DATA  (cannot claim interest)
  - gate passes + scorer  -> RECOMMENDED if propensity >= RECOMMEND_THRESHOLD
                             and confidence >= CONFIDENCE_MIN, else
                             NOT_RECOMMENDED

The scorer is optional and pluggable (P2's models land as a drop-in).
Carbon impact is computed for ALL four products — deterministic, cheap, and
useful for audit / LLM context even when a product is ruled out.

results.db (hour-07:00 handoff to P4 LLM + P5 product):
  recommendations  one row per customer (full JSON payload)
  opportunities    one row per customer x product, flattened for SQL queries

Run: python -m engine.recommender --data data/generated_small --limit 50
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from contracts.schema import (  # noqa: E402
    CustomerRecommendation, OpportunityResult, Status,
)
from engine.carbon import (  # noqa: E402
    gp01_ev, gp02_green_home, gp03_solar, gp04_paperless,
)
from engine.factors import Factors  # noqa: E402
from engine.rules_gate import PRODUCTS, gate_all  # noqa: E402

RECOMMEND_THRESHOLD = 0.5   # propensity needed to surface an offer
CONFIDENCE_MIN = 0.4        # A11: starts here, tune with calibration (07:30-08:00)

CARBON_FN = {"GP01": gp01_ev, "GP02": gp02_green_home,
             "GP03": gp03_solar, "GP04": gp04_paperless}
ACTION = {
    "GP01": "Explore EV finance",
    "GP02": "Explore the green home loan",
    "GP03": "Explore solar finance",
    "GP04": "Switch to paperless statements",
}


def recommend_one(facts: dict[str, Any],
                  factors: Factors,
                  scores: Optional[dict[str, Any]] = None,
                  customer_id: str = "unknown",
                  data_cutoff=None,
                  data_timestamps: Optional[dict] = None,
                  generated_at: Optional[datetime] = None,
                  ) -> CustomerRecommendation:
    """Assemble the contract object for one customer. Pure given its inputs.

    scores: optional {product_id: dict(propensity, confidence, reason_codes,
            evidence, model_version)}. None = no model available yet.
    """
    scores = scores or {}
    verdicts = gate_all(facts)
    opportunities: list[OpportunityResult] = []

    for pid in PRODUCTS:
        v = verdicts[pid]
        impact = CARBON_FN[pid](facts, factors)
        score = scores.get(pid)

        if v.ruled_out:
            status = Status.RULED_OUT
            propensity = confidence = None
            reason_codes: list[str] = []
            evidence: list = []
            model_version = None
            action = None
        elif score is None:
            status = Status.INSUFFICIENT_DATA
            propensity = confidence = None
            reason_codes, evidence, model_version, action = [], [], None, None
        else:
            propensity = float(score["propensity"])
            confidence = float(score["confidence"])
            reason_codes = list(score.get("reason_codes", []))
            evidence = list(score.get("evidence", []))
            model_version = score.get("model_version")
            ok = (propensity >= RECOMMEND_THRESHOLD
                  and confidence >= CONFIDENCE_MIN)
            status = Status.RECOMMENDED if ok else Status.NOT_RECOMMENDED
            action = ACTION[pid] if ok else None

        opportunities.append(OpportunityResult(
            opportunity=v.opportunity,
            product_id=pid,
            status=status,
            propensity=propensity,
            confidence=confidence,
            reason_codes=reason_codes,
            rule_out_codes=v.rule_out_codes,
            data_quality_codes=v.data_quality_codes,
            evidence=evidence,
            impact=impact,
            action=action,
            model_version=model_version,
            needs_human_review=v.needs_human_review,
        ))

    dq = sorted({c for op in opportunities for c in op.data_quality_codes})
    return CustomerRecommendation(
        customer_id=customer_id,
        data_cutoff=data_cutoff or C.CUTOFF_DATE,
        data_timestamps=data_timestamps or {},
        generated_at=generated_at or datetime.now(),
        opportunities=opportunities,
        customer_data_quality_codes=dq,
    )


def recommend_all(frame, factors: Factors,
                  scorer=None) -> Iterator[CustomerRecommendation]:
    """Stream recommendations for every customer in the frame.

    scorer: callable(facts) -> scores dict (see recommend_one), or None.
    """
    for cid, facts in frame.iter_facts():
        scores = scorer(facts) if scorer else None
        yield recommend_one(
            facts, factors, scores=scores, customer_id=cid,
            data_cutoff=frame.data_cutoff,
            data_timestamps=frame.data_timestamps,
        )


# ----------------------------------------------------------------------
# results.db handoff
# ----------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendations (
    customer_id     TEXT PRIMARY KEY,
    data_cutoff     TEXT NOT NULL,
    generated_at    TEXT NOT NULL,
    data_timestamps TEXT NOT NULL,
    payload         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS opportunities (
    customer_id       TEXT NOT NULL,
    product_id        TEXT NOT NULL,
    opportunity       TEXT NOT NULL,
    status            TEXT NOT NULL,
    propensity        REAL,
    confidence        REAL,
    needs_human_review INTEGER NOT NULL,
    rule_out_codes    TEXT NOT NULL,
    reason_codes      TEXT NOT NULL,
    data_quality_codes TEXT NOT NULL,
    impact_primary    REAL,
    impact_json       TEXT NOT NULL,
    action            TEXT,
    payload           TEXT NOT NULL,
    PRIMARY KEY (customer_id, product_id)
);
"""


def _primary_impact(op: OpportunityResult) -> Optional[float]:
    for e in op.impact:
        if e.metric == "emissions_kg_co2e" and e.status == "OK":
            return float(e.value)
    return None


def write_results_db(recs: Iterator[CustomerRecommendation],
                     db_path: Path | str | None = None) -> dict[str, int]:
    """Write recommendations + opportunities tables. Re-run safe (upsert)."""
    path = Path(db_path) if db_path else C.ROOT / "artifacts" / "results.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()  # clean slate each run: handoff must be self-consistent
    con = sqlite3.connect(path)
    try:
        con.executescript(_SCHEMA)
        n_rec = n_opp = 0
        for rec in recs:
            con.execute(
                "INSERT OR REPLACE INTO recommendations VALUES (?,?,?,?,?)",
                (rec.customer_id, rec.data_cutoff.isoformat(),
                 rec.generated_at.isoformat(),
                 json.dumps({k: (v.isoformat() if v else None)
                             for k, v in rec.data_timestamps.items()}),
                 rec.model_dump_json()))
            for op in rec.opportunities:
                con.execute(
                    "INSERT OR REPLACE INTO opportunities VALUES "
                    "(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (rec.customer_id, op.product_id, op.opportunity.value,
                     op.status.value, op.propensity, op.confidence,
                     int(op.needs_human_review),
                     json.dumps(op.rule_out_codes),
                     json.dumps(op.reason_codes),
                     json.dumps(op.data_quality_codes),
                     _primary_impact(op),
                     json.dumps([e.model_dump(mode="json") for e in op.impact]),
                     op.action, op.model_dump_json()))
                n_opp += 1
            n_rec += 1
        con.commit()
    finally:
        con.close()
    return {"customers": n_rec, "opportunities": n_opp, "db": str(path)}


def load_recommender_db(db_path: Path | str) -> CustomerRecommendation:
    """Read one recommendation back out of results.db (handoff consumers)."""
    con = sqlite3.connect(db_path)
    try:
        row = con.execute(
            "SELECT payload FROM recommendations LIMIT 1").fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"no recommendations in {db_path}")
    return CustomerRecommendation.model_validate_json(row[0])


# ----------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR,
                    help="generated data dir (default: data/generated)")
    ap.add_argument("--features", type=Path, default=None,
                    help="features.csv path (default: artifacts/features.csv "
                         "if present, else engine.standins)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only first N customers (0 = all)")
    ap.add_argument("--db", type=Path, default=C.ROOT / "artifacts" / "results.db")
    args = ap.parse_args()

    from engine.inputs import load_features
    frame = None
    if args.features and args.features.exists():
        frame = load_features(args.features, data_dir=args.data)
    elif (C.ROOT / "artifacts" / "features.csv").exists():
        frame = load_features(data_dir=args.data)
    else:
        from engine.standins import build_frame
        print("features.csv not found — using engine.standins (dev fallback)")
        frame = build_frame(data_dir=args.data)

    factors = Factors.load()
    gen_at = datetime.now()

    def _stream() -> Iterator[CustomerRecommendation]:
        for i, rec in enumerate(recommend_all(frame, factors)):
            if args.limit and i >= args.limit:
                break
            yield rec

    stats = write_results_db(_stream(), args.db)
    print(f"results.db written: {stats['customers']} customers, "
          f"{stats['opportunities']} opportunity rows -> {stats['db']}")

    # summary from the db
    con = sqlite3.connect(args.db)
    try:
        rows = con.execute(
            "SELECT product_id, status, COUNT(*), "
            "ROUND(AVG(COALESCE(propensity,-1)),3), "
            "SUM(impact_primary) FROM opportunities "
            "GROUP BY product_id, status ORDER BY product_id, status").fetchall()
        print(f"{'product':8s} {'status':18s} {'n':>6s} {'avg_prop':>9s} "
              f"{'sum_kg':>12s}")
        for pid, st, n, p, kg in rows:
            print(f"{pid:8s} {st:18s} {n:6d} {p:9.3f} "
                  f"{(kg or 0):12.1f}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
