"""
engine.recommender — assemble one CustomerRecommendation per customer (FR5/FR6).

Pipeline per customer:
  facts -> rules_gate (FR7, never overridden) -> ML score (if available) ->
  carbon impact (ONLY for products not ruled out) -> CustomerRecommendation

Status logic:
  - gate RULED_OUT        -> Status.RULED_OUT (codes from gate; no action;
                             impact = NOT_APPLICABLE skeletons, not computed)
  - gate passes, no scorer-> Status.INSUFFICIENT_DATA (cannot claim interest)
  - gate passes + scorer  -> RECOMMENDED iff propensity >= threshold[pid]
                             and confidence >= threshold[pid]; else
                             NOT_RECOMMENDED

Thresholds: artifacts/thresholds.json (models.thresholds, ML split) when
present; the 0.5 constant is FALLBACK ONLY and prints a loud WARNING —
base rates are 5-20%, so 0.5 would recommend almost nobody.

Scorer: artifacts/propensity_scores.csv (Nohith, models.propensity). Columns:
  customer_id, product_id, split, propensity, propensity_uncalibrated,
  confidence, agreement, completeness, reason_codes, data_quality_codes,
  evidence_json, model_version
reason_codes / data_quality_codes / evidence_json are JSON lists (json.loads);
empty string means [].

results.db (handoff to P4 LLM + P5 product):
  recommendations  one row per customer (full JSON payload)
  opportunities    one row per customer x product, flattened incl. split,
                   region, age, income_band_ord, emissions_status, energy_kwh,
                   energy_status, paper_sheets, digital_adoption,
                   emissions_kg_co2e, expected_kg_co2e_weighted
  run_meta         one key/value row per run (what produced this db)

Run: python -m engine.recommender --data data/generated
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from contracts.schema import (  # noqa: E402
    CustomerRecommendation, ImpactEstimate, OpportunityResult, Status,
)
from engine.carbon import (  # noqa: E402
    gp01_ev, gp02_green_home, gp03_solar, gp04_paperless,
)
from engine.factors import Factors  # noqa: E402
from engine.rules_gate import PRODUCTS, gate_all  # noqa: E402

RECOMMEND_THRESHOLD = 0.5   # FALLBACK ONLY — real thresholds from thresholds.json
CONFIDENCE_MIN = 0.6        # see reports/ml/confidence_distribution.md: median
                            # confidence is 0.91-0.94 and at most ~2% of
                            # customers fall below 0.6 (GP01 0.7%, GP02 2.0%,
                            # GP03 2.2%, GP04 0.6%). 0.6 therefore keeps
                            # virtually all customers in play while catching
                            # multi-issue cases (low agreement AND low
                            # completeness) that a single flag would miss.
                            # Below it: INSUFFICIENT_DATA, never an auto-offer.

CARBON_FN = {"GP01": gp01_ev, "GP02": gp02_green_home,
             "GP03": gp03_solar, "GP04": gp04_paperless}
# Customer action text comes from the product reference file (single source of truth, matches the problem
# statement's examples, e.g. "Explore EV options", "Go paperless").
ACTION = dict(pd.read_csv(C.REFERENCE_DIR / "green_products.csv",
                          usecols=["product_id", "customer_action"]).itertuples(index=False))
# Uncertainty band per product for emissions estimates: each key input (DESNZ factor or team assumption) is
# moved +/-20% one at a time in engine.sensitivity; the per-input swings are combined as a root-sum-of-squares.
# Conservative for GP01 (petrol and diesel factors both counted although each customer uses one).
SENSITIVITY_CSV = C.ROOT / "reports" / "carbon" / "sensitivity.csv"


def _range_pct() -> dict[str, float]:
    try:
        s = pd.read_csv(SENSITIVITY_CSV)
    except FileNotFoundError:
        return {}
    out = {}
    for pid in ("GP01", "GP02", "GP03", "GP04"):
        col = f"pct_{pid}"
        if col in s:
            swing = s.dropna(subset=[col]).groupby("variable")[col].apply(lambda x: x.abs().max())
            out[pid] = float((swing ** 2).sum() ** 0.5) / 100
    return out


RANGE_PCT = _range_pct()


def with_range(pid: str, impact: list[ImpactEstimate]) -> list[ImpactEstimate]:
    """Attach a low-high band to each OK emissions estimate (value itself unchanged)."""
    pct = RANGE_PCT.get(pid)
    if not pct:
        return impact
    out = []
    for e in impact:
        if e.metric == "emissions_kg_co2e" and e.status == "OK" and e.value is not None:
            lo, hi = e.value * (1 - pct), e.value * (1 + pct)
            e = e.model_copy(update={
                "inputs": {**e.inputs, "uncertainty_range": {
                    "low": round(lo, 1), "high": round(hi, 1), "plus_minus_pct": round(pct * 100, 1),
                    "method": "each key input +/-20% (engine.sensitivity), combined as root-sum-of-squares"}},
                "assumptions": [*e.assumptions,
                                f"Uncertainty: about +/-{pct * 100:.0f}% ({lo:,.0f} to {hi:,.0f} kg CO2e per year) "
                                "when each key factor and assumption varies by +/-20%."]})
        out.append(e)
    return out


# Data-quality codes that are relevant to each product's opportunity. Mirrors the confidence penalties in
# models/confidence.py (PENALTIES), so the codes shown with an offer are the ones that lowered its confidence.
# Every flag still appears in the customer-level customer_data_quality_codes.
DQ_RELEVANT = {
    "GP01": {"MISSING_MILEAGE", "CONFLICT_EV_WITH_FUEL_SPEND", "THIN_TRANSACTION_HISTORY",
             "MISSING_SUSTAINABILITY_PREFERENCE", "MISSING_DEMOGRAPHICS"},
    "GP02": {"MISSING_ENERGY_DATA", "THIN_TRANSACTION_HISTORY", "MISSING_SUSTAINABILITY_PREFERENCE",
             "MISSING_DEMOGRAPHICS"},
    "GP03": {"MISSING_ENERGY_DATA", "THIN_TRANSACTION_HISTORY", "MISSING_SUSTAINABILITY_PREFERENCE",
             "MISSING_DEMOGRAPHICS"},
    "GP04": {"THIN_TRANSACTION_HISTORY", "MISSING_DEMOGRAPHICS"},
}
# metric skeletons for RULED_OUT products (value stays None)
NA_METRICS = {
    "GP01": [("emissions_kg_co2e", "kg CO2e"), ("energy_kwh", "kWh")],
    "GP02": [("emissions_kg_co2e", "kg CO2e"), ("energy_kwh", "kWh")],
    "GP03": [("emissions_kg_co2e", "kg CO2e"), ("energy_kwh", "kWh")],
    "GP04": [("paper_sheets", "sheets"), ("emissions_kg_co2e", "kg CO2e"),
             ("digital_adoption", "account switched to digital")],
}

THRESHOLDS_PATH = C.ROOT / "artifacts" / "thresholds.json"
SCORES_PATH = C.ROOT / "artifacts" / "propensity_scores.csv"


# ----------------------------------------------------------------------
# thresholds + scorer
# ----------------------------------------------------------------------
def load_thresholds(path: Path | str | None = None) -> dict[str, tuple[float, float]]:
    """artifacts/thresholds.json -> {product_id: (min_propensity, min_confidence)}.

    Canonical shape is the ML file from models.thresholds (FINAL):
        {"method": ..., "products": {"GP01": {"threshold": 0.137, ...}, ...}}
    Tolerated legacy shapes: per-product dicts at top level
    ({"GP01": {"propensity": 0.1}}) or a flat {"propensity": ..., "confidence": ...}.
    min_confidence always comes from CONFIDENCE_MIN (global).

    Missing or unparseable file: LOUD warning on stderr and fallback to
    RECOMMEND_THRESHOLD=0.5 — never silently.
    """
    p = Path(path) if path else THRESHOLDS_PATH
    raw: dict = {}
    if not p.exists():
        print(f"WARNING: thresholds file MISSING at {p} — falling back to "
              f"RECOMMEND_THRESHOLD={RECOMMEND_THRESHOLD} for every product. "
              f"Run `python -m models.thresholds` first.", file=sys.stderr)
    else:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"WARNING: thresholds file UNREADABLE at {p} ({e}) — "
                  f"falling back to RECOMMEND_THRESHOLD={RECOMMEND_THRESHOLD} "
                  f"for every product.", file=sys.stderr)
            raw = {}
    flat_p = float(raw.get("propensity", RECOMMEND_THRESHOLD))
    products = raw.get("products") if isinstance(raw.get("products"), dict) else {}
    out: dict[str, tuple[float, float]] = {}
    for pid in PRODUCTS:
        if pid in products and isinstance(products[pid], dict) and "threshold" in products[pid]:
            out[pid] = (float(products[pid]["threshold"]), CONFIDENCE_MIN)
        elif isinstance(raw.get(pid), dict):
            out[pid] = (float(raw[pid].get("propensity", flat_p)), CONFIDENCE_MIN)
        else:
            out[pid] = (flat_p, CONFIDENCE_MIN)
    return out


def _json_list(v: Any) -> list:
    """'' / NaN / None -> []; valid JSON list -> list; anything else -> []."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return []
    try:
        parsed = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def load_scorer(scores_csv: Path | str | None = None
                ) -> Optional[Callable[[dict], dict]]:
    """Build scorer(facts) -> scores from Nohith's propensity_scores.csv.

    Returns None when the file does not exist yet.
    """
    p = Path(scores_csv) if scores_csv else SCORES_PATH
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    needed = {"customer_id", "product_id", "propensity", "confidence"}
    if not needed <= set(df.columns):
        raise ValueError(f"propensity_scores.csv missing columns: "
                         f"{sorted(needed - set(df.columns))}")
    idx: dict[tuple[str, str], pd.Series] = {
        (r["customer_id"], r["product_id"]): r for _, r in df.iterrows()
    }

    def scorer(facts: dict) -> dict:
        cid = str(facts.get("customer_id", ""))
        out: dict[str, dict] = {}
        for pid in PRODUCTS:
            row = idx.get((cid, pid))
            if row is None:
                continue
            try:
                prop = float(row["propensity"])
                conf = float(row["confidence"])
            except (TypeError, ValueError):
                continue
            out[pid] = {
                "propensity": prop,
                "confidence": conf,
                "reason_codes": _json_list(row.get("reason_codes")),
                "data_quality_codes": _json_list(row.get("data_quality_codes")),
                "evidence": _json_list(row.get("evidence_json")),
                "model_version": row.get("model_version") or None,
            }
        return out

    return scorer


def _na_impact(product_id: str, reason: str) -> list[ImpactEstimate]:
    return [
        ImpactEstimate(metric=m, value=None, unit=u, status="NOT_APPLICABLE",
                       formula=f"not calculated: {reason}",
                       inputs={}, assumptions=[reason])
        for m, u in NA_METRICS[product_id]
    ]


def recommend_one(facts: dict[str, Any],
                  factors: Factors,
                  scores: Optional[dict[str, Any]] = None,
                  customer_id: str = "unknown",
                  data_cutoff=None,
                  data_timestamps: Optional[dict] = None,
                  generated_at: Optional[datetime] = None,
                  thresholds: Optional[dict[str, tuple[float, float]]] = None,
                  ) -> CustomerRecommendation:
    """Assemble the contract object for one customer. Pure given its inputs."""
    scores = scores or {}
    thr = thresholds or {}
    verdicts = gate_all(facts)
    opportunities: list[OpportunityResult] = []
    customer_dq: set[str] = set()

    for pid in PRODUCTS:
        v = verdicts[pid]
        score = scores.get(pid)

        if v.ruled_out:
            status = Status.RULED_OUT
            propensity = confidence = None
            reason_codes: list[str] = []
            evidence: list = []
            model_version = None
            action = None
            impact = _na_impact(pid, "ruled out: " + ", ".join(v.rule_out_codes))
            score_dq: list[str] = []
        else:
            impact = with_range(pid, CARBON_FN[pid](facts, factors))
            if score is None:
                status = Status.INSUFFICIENT_DATA
                propensity = confidence = None
                reason_codes, evidence, model_version, action = [], [], None, None
                score_dq = []
            else:
                propensity = float(score["propensity"])
                confidence = float(score["confidence"])
                reason_codes = list(score.get("reason_codes", []))
                evidence = list(score.get("evidence", []))
                model_version = score.get("model_version")
                score_dq = list(score.get("data_quality_codes", []))
                min_p, min_c = thr.get(pid, (RECOMMEND_THRESHOLD, CONFIDENCE_MIN))
                if confidence < min_c:
                    # below CONFIDENCE_MIN: we cannot responsibly claim
                    # interest either way -> INSUFFICIENT_DATA, not a
                    # NOT_RECOMMENDED (which would assert "not interested")
                    status = Status.INSUFFICIENT_DATA
                    action = None
                elif propensity >= min_p:
                    status = Status.RECOMMENDED
                    action = ACTION[pid]
                else:
                    status = Status.NOT_RECOMMENDED
                    action = None

        customer_dq.update(v.data_quality_codes)
        dq = sorted({*(c for c in v.data_quality_codes if c in DQ_RELEVANT[pid]), *score_dq})
        if v.needs_human_review:
            # contract invariant: a review-flagged opportunity never carries
            # an automated action — a human decides, not the engine
            action = None
        opportunities.append(OpportunityResult(
            opportunity=v.opportunity,
            product_id=pid,
            status=status,
            propensity=propensity,
            confidence=confidence,
            reason_codes=reason_codes,
            rule_out_codes=v.rule_out_codes,
            data_quality_codes=dq,
            evidence=evidence,
            impact=impact,
            action=action,
            model_version=model_version,
            needs_human_review=v.needs_human_review,
        ))

    dq_all = sorted(customer_dq | {c for op in opportunities for c in op.data_quality_codes})
    return CustomerRecommendation(
        customer_id=customer_id,
        data_cutoff=data_cutoff or C.CUTOFF_DATE,
        data_timestamps=data_timestamps or {},
        generated_at=generated_at or datetime.now(),
        opportunities=opportunities,
        customer_data_quality_codes=dq_all,
    )


def recommend_all(frame, factors: Factors,
                  scorer: Optional[Callable[[dict], dict]] = None,
                  thresholds: Optional[dict[str, tuple[float, float]]] = None,
                  ) -> Iterator[CustomerRecommendation]:
    """Stream recommendations for every customer in the frame."""
    for cid, facts in frame.iter_facts():
        scores = scorer(facts) if scorer else None
        yield recommend_one(
            facts, factors, scores=scores, customer_id=cid,
            data_cutoff=frame.data_cutoff,
            data_timestamps=frame.data_timestamps,
            thresholds=thresholds,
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
    split             TEXT,
    region            TEXT,
    age               REAL,
    income_band_ord   REAL,
    propensity        REAL,
    confidence        REAL,
    needs_human_review INTEGER NOT NULL,
    rule_out_codes    TEXT NOT NULL,
    reason_codes      TEXT NOT NULL,
    data_quality_codes TEXT NOT NULL,
    emissions_status  TEXT,
    emissions_kg_co2e  REAL,
    expected_kg_co2e_weighted REAL,
    energy_kwh        REAL,
    energy_status     TEXT,
    paper_sheets      REAL,
    digital_adoption  REAL,
    impact_json       TEXT NOT NULL,
    action            TEXT,
    payload           TEXT NOT NULL,
    PRIMARY KEY (customer_id, product_id)
);
CREATE TABLE IF NOT EXISTS run_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _impact_map(op: OpportunityResult) -> dict[str, ImpactEstimate]:
    return {e.metric: e for e in op.impact}


def _val(e: Optional[ImpactEstimate]) -> Optional[float]:
    if e is None or e.status != "OK" or e.value is None:
        return None
    return float(e.value)


def write_results_db(recs: Iterator[CustomerRecommendation],
                     db_path: Path | str | None = None,
                     customer_meta: Optional[dict[str, dict]] = None,
                     run_meta: Optional[dict[str, Any]] = None) -> dict[str, int]:
    """Write recommendations + opportunities + run_meta. Re-run safe (replaces)."""
    path = Path(db_path) if db_path else C.ROOT / "artifacts" / "results.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()  # clean slate each run: handoff must be self-consistent
    meta = customer_meta or {}
    con = sqlite3.connect(path)
    try:
        con.executescript(_SCHEMA)
        n_rec = n_opp = 0
        gen_at = None
        cutoff = None
        for rec in recs:
            gen_at = rec.generated_at.isoformat()
            cutoff = rec.data_cutoff.isoformat()
            con.execute(
                "INSERT OR REPLACE INTO recommendations VALUES (?,?,?,?,?)",
                (rec.customer_id, cutoff, gen_at,
                 json.dumps({k: (v.isoformat() if v else None)
                             for k, v in rec.data_timestamps.items()}),
                 rec.model_dump_json()))
            m = meta.get(rec.customer_id, {})
            for op in rec.opportunities:
                im = _impact_map(op)
                em = im.get("emissions_kg_co2e")
                en = im.get("energy_kwh")
                sh = im.get("paper_sheets")
                da = im.get("digital_adoption")
                em_kg = _val(em)
                weighted = (float(op.propensity) * em_kg
                            if (op.propensity is not None and em_kg is not None)
                            else None)
                con.execute(
                    "INSERT OR REPLACE INTO opportunities VALUES "
                    "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (rec.customer_id, op.product_id, op.opportunity.value,
                     op.status.value,
                     m.get("split"), m.get("region"), m.get("age"),
                     m.get("income_band_ord"),
                     op.propensity, op.confidence,
                     int(op.needs_human_review),
                     json.dumps(op.rule_out_codes),
                     json.dumps(op.reason_codes),
                     json.dumps(op.data_quality_codes),
                     em.status if em else None,
                     em_kg,
                     weighted,
                     _val(en),
                     en.status if en else None,
                     _val(sh),
                     _val(da),
                     json.dumps([e.model_dump(mode="json") for e in op.impact]),
                     op.action, op.model_dump_json()))
                n_opp += 1
            n_rec += 1
        con.commit()

        rm = dict(run_meta or {})
        rm.setdefault("generated_at", gen_at)
        rm.setdefault("data_cutoff", cutoff)
        rm["n_customers"] = str(n_rec)
        rm["n_opportunities"] = str(n_opp)
        con.executemany(
            "INSERT OR REPLACE INTO run_meta VALUES (?,?)",
            [(k, "" if v is None else str(v)) for k, v in rm.items()])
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
# one-stop API (P5): loads everything itself, caches by path
# ----------------------------------------------------------------------
_ONE_STOP: dict[str, Any] = {}


def _cached(key: str, builder):
    if key not in _ONE_STOP:
        _ONE_STOP[key] = builder()
    return _ONE_STOP[key]


def recommend(customer_id: str,
              data_dir: Path | str | None = None,
              features_path: Path | str | None = None,
              scores_path: Path | str | None = None,
              thresholds_path: Path | str | None = None,
              ) -> CustomerRecommendation:
    """Build one customer's full recommendation, loading all inputs itself.

    P5's API entry point: features.csv, propensity_scores.csv,
    thresholds.json and the factor CSVs are loaded once and cached per path.
    Raises KeyError for an unknown customer_id.
    """
    from engine.inputs import load_features
    d = Path(data_dir) if data_dir else C.GENERATED_DIR
    fpath = Path(features_path) if features_path else (
        C.ROOT / "artifacts" / "features.csv")
    spath = Path(scores_path) if scores_path else SCORES_PATH
    tpath = Path(thresholds_path) if thresholds_path else THRESHOLDS_PATH

    frame = _cached(f"frame:{fpath.resolve()}:{d}",
                    lambda: load_features(fpath, data_dir=d))
    factors = _cached("factors", Factors.load)
    scorer = _cached(f"scorer:{spath.resolve()}", lambda: load_scorer(spath))
    thresholds = _cached(f"thr:{tpath.resolve()}",
                         lambda: load_thresholds(tpath))
    facts = frame.facts(customer_id)  # KeyError if unknown
    scores = scorer(facts) if scorer else None
    return recommend_one(facts, factors, scores=scores,
                         customer_id=customer_id,
                         data_cutoff=frame.data_cutoff,
                         data_timestamps=frame.data_timestamps,
                         thresholds=thresholds)


# ----------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR,
                    help="generated data dir (default: data/generated)")
    ap.add_argument("--features", type=Path,
                    default=C.ROOT / "artifacts" / "features.csv",
                    help="features.csv from pipeline.features / features_standin")
    ap.add_argument("--scores", type=Path, default=SCORES_PATH)
    ap.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    ap.add_argument("--limit", type=int, default=0,
                    help="only first N customers (0 = all)")
    ap.add_argument("--db", type=Path, default=C.ROOT / "artifacts" / "results.db")
    ap.add_argument("--export-test", type=Path, nargs="?",
                    const=C.ROOT / "predictions" / "test_recommendations.csv",
                    default=None,
                    help="also write test-split rows to CSV "
                         "(default path predictions/test_recommendations.csv); "
                         "run ONCE at the hour-18 freeze")
    args = ap.parse_args()

    if not args.features.exists():
        sys.exit(f"features.csv not found: {args.features}\n"
                 f"Produce it first:\n"
                 f"  python -m pipeline.features --data {args.data}")

    from engine.inputs import load_features
    frame = load_features(args.features, data_dir=args.data)
    print(f"features: {len(frame)} customers from {args.features}")

    splits_path = args.data / "splits.csv"
    splits: dict[str, str] = {}
    if splits_path.exists():
        sdf = pd.read_csv(splits_path, dtype=str)
        splits = dict(zip(sdf["customer_id"], sdf["split"]))
    customer_meta: dict[str, dict] = {}
    for cid, facts in frame.iter_facts():
        customer_meta[cid] = {
            "split": splits.get(cid),
            "region": facts.get("region"),
            "age": None if pd.isna(facts.get("age")) else float(facts["age"]),
            "income_band_ord": (None if pd.isna(facts.get("income_band_ord"))
                                else float(facts["income_band_ord"])),
        }

    factors = Factors.load()
    thresholds = load_thresholds(args.thresholds)
    src_txt = ", ".join(f"{p}={v[0]:.3g}/{v[1]:.3g}" for p, v in
                        sorted(thresholds.items()))
    print(f"thresholds (propensity/confidence): {src_txt or 'FALLBACK 0.5/0.4'}")
    scorer = load_scorer(args.scores)
    scorer_msg = (f"loaded {args.scores}" if scorer
                  else "none (INSUFFICIENT_DATA for gate-passing)")
    print(f"scorer: {scorer_msg}")
    gen_at = datetime.now()

    def _stream() -> Iterator[CustomerRecommendation]:
        for i, rec in enumerate(recommend_all(frame, factors, scorer=scorer,
                                              thresholds=thresholds)):
            if args.limit and i >= args.limit:
                break
            yield rec

    run_meta = {
        "generated_at": gen_at.isoformat(),
        "data_dir": str(args.data),
        "features_source": str(args.features),
        "propensity_scores_source": (str(args.scores) if scorer else None),
        "thresholds_source": (str(args.thresholds)
                              if args.thresholds.exists() else "fallback"),
        "thresholds_json": json.dumps({k: list(v) for k, v in thresholds.items()}),
        "confidence_min": str(CONFIDENCE_MIN),
        "totals_label": ("sums are MAXIMUM POTENTIAL if every eligible "
                         "customer switched; dashboard headline should be "
                         "expected impact = propensity x impact "
                         "(expected_kg_co2e_weighted)"),
        "data_timestamps_json": json.dumps(
            {k: (v.isoformat() if v else None)
             for k, v in frame.data_timestamps.items()}),
    }
    stats = write_results_db(_stream(), args.db,
                             customer_meta=customer_meta, run_meta=run_meta)
    print(f"results.db written: {stats['customers']} customers, "
          f"{stats['opportunities']} opportunity rows -> {stats['db']}")

    con = sqlite3.connect(args.db)
    try:
        if args.export_test:
            args.export_test.parent.mkdir(parents=True, exist_ok=True)
            trows = con.execute(
                "SELECT customer_id, product_id, status, action, propensity, "
                "confidence, needs_human_review, rule_out_codes, reason_codes, "
                "data_quality_codes, emissions_kg_co2e, "
                "expected_kg_co2e_weighted, energy_kwh, paper_sheets, "
                "digital_adoption, impact_json, payload "
                "FROM opportunities WHERE split='test' "
                "ORDER BY customer_id, product_id").fetchall()
            cols = ["customer_id", "product_id", "status", "action",
                    "propensity", "confidence", "needs_human_review",
                    "rule_out_codes", "reason_codes", "data_quality_codes",
                    "emissions_kg_co2e", "expected_kg_co2e_weighted",
                    "energy_kwh", "paper_sheets", "digital_adoption",
                    "impact_json", "payload"]
            pd.DataFrame(trows, columns=cols).to_csv(args.export_test,
                                                     index=False)
            print(f"test-split export: {len(trows)} rows -> "
                  f"{args.export_test}  (freeze deliverable — do not "
                  f"regenerate without team agreement)")
        rows = con.execute(
            "SELECT product_id, status, COUNT(*), "
            "ROUND(AVG(COALESCE(propensity,-1)),3), "
            "ROUND(SUM(COALESCE(emissions_kg_co2e,0)),1), "
            "ROUND(SUM(COALESCE(expected_kg_co2e_weighted,0)),1) "
            "FROM opportunities GROUP BY product_id, status "
            "ORDER BY product_id, status").fetchall()
        print("sums = MAXIMUM POTENTIAL if every customer in that status "
              "switched; expected (propensity-weighted) shown for RECOMMENDED")
        print(f"{'product':8s} {'status':18s} {'n':>6s} {'avg_prop':>9s} "
              f"{'max_pot_kg':>12s} {'expected_kg':>12s}")
        for pid, st, n, p, kg, exp in rows:
            print(f"{pid:8s} {st:18s} {n:6d} {p:9.3f} {kg:12.1f} {exp:12.1f}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
