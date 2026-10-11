"""
HTTP API for the Green Customer Insights Platform (FastAPI).

Thin wrapper: no business logic lives here.
  engine.recommender.recommend(customer_id) -> CustomerRecommendation  (ML scores + rules gate + carbon engine)
  llm.explain.explain(rec)                  -> customer-friendly text, grounded in that JSON only
                                               (falls back to a fixed template if Gemini is unavailable)

Endpoints
  GET /health                                   readiness, data cutoff, model versions, LLM key present
  GET /customers?split=val&limit=50&offset=0    customer ids (for a picker)
  GET /scenarios                                judge scenarios -> counts + example customer ids
  GET /scenarios/{scenario}?limit=20            customer ids for one scenario
  GET /customers/{customer_id}/recommendation   CustomerRecommendation JSON (contracts/schema.py)
  GET /customers/{customer_id}/insights         recommendation + LLM explanation
        ?use_llm=false                          skip Gemini, use the deterministic template
  GET /customers/{customer_id}/profile          Customer 360 view (FR1), from artifacts/customer360.csv
  GET /business/summary?split=                  FR6 headline numbers: customers analysed, opportunities by product
                                                and status, expected + maximum-potential impact, reported
                                                separately for CO2e, energy, paper and digital adoption
  GET /business/segments?product=GP01&by=region top segments (region / age_band / income_band) for a product
  GET /business/customers?product=GP01          top recommended customers by estimated interest (shortlist)
  GET /business/contacts?product=GP01&sort=propensity|impact   ranked contact list incl. expected CO2e
  POST /customers/{customer_id}/responses       record "interested" / "not_now" / "not_interested" for a product
  GET  /customers/{customer_id}/responses       that customer's response history
  GET  /customers/{customer_id}/memory          recommendation before vs after memory, and what changed
  GET  /responses?limit=50                      latest responses across customers (firm follow-up list)
  GET  /customers/{customer_id}/optional        optional products GP05 Green Investments / GP06 Green Loans
                                                (same contract, built separately by python -m models.optional)
  GET  /business/optional?split=                optional products: status counts, expected take-ups, impact
  Memory (optional extension) only reorders suggestions and withholds actions during a cool-down; it never
  changes status, propensity, confidence, reason codes or impact. ?memory=false shows the raw recommendation.

Business endpoints read artifacts/results.db (python -m engine.recommender, P3).

Run (from the repo root, after `python run_all.py`):
  uvicorn api.main:app --port 8000          then open http://127.0.0.1:8000/docs
  python -m api.main                        same, on port 8000
Gemini key (optional): GEMINI_API_KEY=... in .env at the repo root. Without it, explanations use the template.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config as C

try:                                    # .env is optional; never required to start the API
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env", override=False)
except ImportError:                     # pragma: no cover
    pass

logger = logging.getLogger("api")
DATA_DIR = C.GENERATED_DIR
STATE: dict[str, Any] = {"ready": False, "error": None, "warmup_seconds": None}
REBUILD_HINT = "Build the data and models first: python run_all.py"
C360_CSV = C.ROOT / "artifacts" / "customer360.csv"
RESULTS_DB = C.ROOT / "artifacts" / "results.db"
INCOME_NAMES = {0: "<20k", 1: "20-35k", 2: "35-50k", 3: "50-75k", 4: "75-100k", 5: "100k+"}
# What energy_kwh means differs by product, so energy is never summed across products.
ENERGY_MEANING = {
    "GP01": "extra electricity needed to charge the EV (added demand, not a saving)",
    "GP02": "household energy saved by the upgrades",
    "GP03": "solar electricity generated and used in the home",
}
IMPACT_LABEL = ("All impact figures are modelled estimates per year (GHG Protocol project-level avoided emissions; "
                "see reports/carbon/methodology.md), not measurements. 'expected' = propensity x impact, summed over "
                "RECOMMENDED opportunities (headline). 'max_potential' = impact if every RECOMMENDED customer adopted. "
                "Digital adoption is reported separately and is not a carbon reduction.")
PROFILE_SECTIONS = {
    "identity": ["customer_id", "postcode", "region", "customer_since", "tenure_months", "months_observed"],
    "demographics": ["age", "income_band", "home_owner", "has_solar_pv", "sustainability_preference", "digital_usage"],
    "vehicle": ["has_vehicle", "vehicle_type", "fuel_type", "vehicle_age", "annual_mileage"],
    "products": ["active_products", "n_products", "has_mortgage", "has_vehicle_loan", "has_investments",
                 "holds_gp01", "holds_gp02", "holds_gp03"],
    "spend_12m_gbp": ["spend_fuel_12m", "spend_electricity_12m", "spend_gas_12m", "spend_public_transport_12m",
                      "spend_home_improvement_12m", "spend_automotive_12m", "spend_utilities_12m", "fuel_txn_count_12m"],
    "energy": ["elec_kwh_12m", "gas_kwh_12m", "energy_months_observed"],
    "digital": ["digital_usage_ord", "paper_statements_last_month", "paper_statements_12m", "digital_txn_mean",
                "branch_visits_mean"],
    "data_quality_flags": ["flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history",
                           "flag_missing_demographics", "flag_conflict_ev_fuel"],
    "data_timestamps": ["last_transaction_date", "last_energy_month", "last_digital_month", "vehicles_as_of"],
}
_FILE_CACHE: dict[str, tuple[float, Any]] = {}


def _cached_file(path, loader):
    """Load a file once; reload automatically if it is rebuilt (mtime changes)."""
    if not path.exists():
        raise HTTPException(503, f"{path.relative_to(C.ROOT)} not found. {REBUILD_HINT}"
                            + (" Then run: python -m engine.recommender" if path == RESULTS_DB else
                               " Then run: python -m pipeline.customer360" if path == C360_CSV else ""))
    mtime = path.stat().st_mtime
    hit = _FILE_CACHE.get(str(path))
    if hit is None or hit[0] != mtime:
        hit = (mtime, loader(path))
        _FILE_CACHE[str(path)] = hit
    return hit[1]


def _clean(v):
    """JSON-safe scalar: NaN -> None, numpy -> python."""
    if v is None or (isinstance(v, float) and v != v):
        return None
    return v.item() if hasattr(v, "item") else v


def _threshold_stat(product_id: str, key: str):
    """Validation precision/recall at the recommendation threshold (artifacts/thresholds.json), if available."""
    import json
    path = C.ROOT / "artifacts" / "thresholds.json"
    try:
        return _cached_file(path, lambda pth: json.loads(pth.read_text()))["products"][product_id][key]
    except (HTTPException, KeyError):
        return None


def _opportunities() -> pd.DataFrame:
    import sqlite3

    def load(path):
        with sqlite3.connect(path) as con:
            df = pd.read_sql("SELECT customer_id, product_id, opportunity, status, split, region, age, "
                             "income_band_ord, propensity, confidence, needs_human_review, emissions_status, "
                             "emissions_kg_co2e, energy_kwh, energy_status, paper_sheets, digital_adoption "
                             "FROM opportunities", con)
            meta = dict(con.execute("SELECT key, value FROM run_meta").fetchall())
        df.attrs["run_meta"] = meta
        return df
    return _cached_file(RESULTS_DB, load)


def _warm_up() -> None:
    """Load features, scores, thresholds and factors once, so the first request is fast."""
    t0 = time.time()
    try:
        from engine.recommender import recommend
        splits = pd.read_csv(DATA_DIR / "splits.csv")
        STATE["splits"] = splits
        recommend(splits["customer_id"].iloc[0])
        STATE.update(ready=True, error=None)
    except Exception as exc:            # keep the server up; /health reports the problem
        STATE.update(ready=False, error=f"{type(exc).__name__}: {exc}")
        logger.exception("warm-up failed")
    STATE["warmup_seconds"] = round(time.time() - t0, 2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _warm_up()
    yield


app = FastAPI(title="Green Customer Insights API", version="1.0",
              description="Recommendations (ML + rules + carbon engine) and grounded explanations per customer.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


def _recommendation(customer_id: str):
    customer_id = customer_id.strip().upper()
    if not STATE["ready"]:
        raise HTTPException(503, f"Not ready: {STATE['error']}. {REBUILD_HINT}")
    from engine.recommender import recommend
    try:
        return recommend(customer_id)
    except KeyError:
        raise HTTPException(404, f"Unknown customer_id '{customer_id}'")


def _model_versions() -> dict[str, str]:
    try:
        s = pd.read_csv(C.ROOT / "artifacts" / "propensity_scores.csv", usecols=["product_id", "model_version"])
        s = s.drop_duplicates(subset=["product_id"])
        return dict(zip(s["product_id"], s["model_version"]))
    except Exception:
        return {}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if STATE["ready"] else "not_ready",
        "error": STATE["error"],
        "hint": None if STATE["ready"] else REBUILD_HINT,
        "warmup_seconds": STATE["warmup_seconds"],
        "data_cutoff": C.CUTOFF_DATE.isoformat(),
        "outcome_window": f"2026-04-01 to {C.OUTCOME_END.isoformat()}",
        "model_versions": _model_versions(),
        "llm_key_present": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    }


@app.get("/customers")
def list_customers(split: Optional[str] = Query(None, pattern="^(train|val|test)$"),
                   limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    splits = STATE.get("splits")
    if splits is None:
        raise HTTPException(503, f"Not ready: {STATE['error']}. {REBUILD_HINT}")
    s = splits if split is None else splits[splits["split"] == split]
    return {"total": int(len(s)), "offset": offset, "limit": limit,
            "customers": s.iloc[offset:offset + limit].to_dict("records")}


def _scenarios() -> pd.DataFrame:
    path = DATA_DIR / "scenario_catalog.csv"
    if not path.exists():
        raise HTTPException(503, f"{path.name} not found. {REBUILD_HINT}")
    return pd.read_csv(path)


@app.get("/scenarios")
def list_scenarios(examples: int = Query(5, ge=0, le=50)) -> dict[str, Any]:
    sc = _scenarios()
    return {name: {"count": int(len(g)), "examples": g["customer_id"].head(examples).tolist()}
            for name, g in sc.groupby("scenario")}


@app.get("/scenarios/{scenario}")
def scenario_customers(scenario: str, limit: int = Query(20, ge=1, le=1000)) -> dict[str, Any]:
    sc = _scenarios()
    g = sc[sc["scenario"] == scenario]
    if g.empty:
        raise HTTPException(404, f"Unknown scenario '{scenario}'. Known: {sorted(sc['scenario'].unique())}")
    return {"scenario": scenario, "count": int(len(g)), "customers": g.head(limit).to_dict("records")}


@app.get("/customers/{customer_id}/profile")
def get_profile(customer_id: str) -> dict[str, Any]:
    customer_id = customer_id.strip().upper()
    c360 = _cached_file(C360_CSV, lambda path: pd.read_csv(path).set_index("customer_id", drop=False))
    if customer_id not in c360.index:
        raise HTTPException(404, f"Unknown customer_id '{customer_id}'")
    row = c360.loc[customer_id]
    out = {sec: {c: _clean(row[c]) for c in cols if c in row.index} for sec, cols in PROFILE_SECTIONS.items()}
    if isinstance(out["products"].get("active_products"), str):
        import json
        out["products"]["active_products"] = json.loads(out["products"]["active_products"])
    return {"customer_id": customer_id, "data_cutoff": C.CUTOFF_DATE.isoformat(),
            "source": "artifacts/customer360.csv (pipeline.customer360, FR1)", **out}


def _impact_block(rec: pd.DataFrame, value_col: str, ok_col: Optional[str] = None) -> dict[str, Any]:
    v = rec[value_col]
    ok = v.notna() if ok_col is None else (rec[ok_col] == "OK") & v.notna()
    return {"expected": round(float((rec.loc[ok, "propensity"] * v[ok]).sum()), 1),
            "max_potential": round(float(v[ok].sum()), 1),
            "opportunities_with_estimate": int(ok.sum()),
            "opportunities_insufficient_data": int((~ok).sum())}


@app.get("/business/summary")
def business_summary(split: Optional[str] = Query(None, pattern="^(train|val|test)$")) -> dict[str, Any]:
    df = _opportunities()
    meta = df.attrs.get("run_meta", {})
    if split:
        df = df[df["split"] == split]
    products, totals = {}, {"emissions_kg_co2e": {"expected": 0.0, "max_potential": 0.0},
                            "paper_sheets": {"expected": 0.0, "max_potential": 0.0},
                            "digital_adoption_accounts": {"expected": 0.0, "max_potential": 0.0}}
    from engine.recommender import RANGE_PCT
    for pid, g in df.groupby("product_id"):
        rec = g[g["status"] == "RECOMMENDED"]
        block = {
            "opportunity": g["opportunity"].iloc[0],
            # what a dashboard should headline for this product (GP04's CO2e is tiny; paper is the real metric)
            "headline_metric": "paper_sheets_per_year" if pid == "GP04" else "emissions_kg_co2e_per_year",
            "status_counts": {k: int(v) for k, v in g["status"].value_counts().items()},
            "eligible": int((g["status"] != "RULED_OUT").sum()),
            "recommended": int(len(rec)),
            "recommended_mean_propensity": _clean(round(rec["propensity"].mean(), 4)) if len(rec) else None,
            "recommended_mean_confidence": _clean(round(rec["confidence"].mean(), 4)) if len(rec) else None,
            "needs_human_review": int(g["needs_human_review"].sum()),
            # Expected take-ups in the outcome window among RECOMMENDED customers = sum of calibrated propensity
            # (a model estimate, not a promise), next to the precision/recall the threshold achieved on validation.
            "expected_take_ups": _clean(round(float(rec["propensity"].sum()), 1)) if len(rec) else 0.0,
            "validation_precision": _threshold_stat(pid, "val_precision"),
            "validation_recall": _threshold_stat(pid, "val_recall"),
            "impact": {"emissions_kg_co2e_per_year": {
                **_impact_block(rec, "emissions_kg_co2e", "emissions_status"),
                "uncertainty_plus_minus_pct": round(RANGE_PCT[pid] * 100, 1) if pid in RANGE_PCT else None}},
        }
        if pid in ENERGY_MEANING:
            block["impact"]["energy_kwh_per_year"] = {**_impact_block(rec, "energy_kwh", "energy_status"),
                                                      "meaning": ENERGY_MEANING[pid]}
        if pid == "GP04":
            block["impact"]["paper_sheets_per_year"] = _impact_block(rec, "paper_sheets")
            block["impact"]["digital_adoption_accounts"] = {
                **_impact_block(rec, "digital_adoption"),
                "note": "accounts switching to digital statements; not a carbon reduction"}
            for key, src in (("paper_sheets", "paper_sheets_per_year"),
                             ("digital_adoption_accounts", "digital_adoption_accounts")):
                for k in ("expected", "max_potential"):
                    totals[key][k] += block["impact"][src][k]
        for k in ("expected", "max_potential"):
            totals["emissions_kg_co2e"][k] += block["impact"]["emissions_kg_co2e_per_year"][k]
        e_pct = RANGE_PCT.get(pid, 0.0)
        exp_e = block["impact"]["emissions_kg_co2e_per_year"]["expected"]
        totals["emissions_kg_co2e"]["expected_low"] = totals["emissions_kg_co2e"].get("expected_low", 0.0) + exp_e * (1 - e_pct)
        totals["emissions_kg_co2e"]["expected_high"] = totals["emissions_kg_co2e"].get("expected_high", 0.0) + exp_e * (1 + e_pct)
        products[pid] = block
    totals = {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in totals.items()}
    totals["energy_kwh"] = "not summed across products: the meaning differs (see each product)"
    return {
        "split": split or "all", "data_cutoff": meta.get("data_cutoff"), "generated_at": meta.get("generated_at"),
        "customers_analysed": int(df["customer_id"].nunique()), "opportunities_analysed": int(len(df)),
        "recommended_total": int((df["status"] == "RECOMMENDED").sum()),
        "needs_human_review_total": int(df["needs_human_review"].sum()),
        "products": products, "impact_totals_per_year": totals, "impact_label": IMPACT_LABEL,
        "source": "artifacts/results.db (engine.recommender, P3)",
    }


@app.get("/business/customers")
def business_customers(product: str = Query(..., pattern="^GP0[1-4]$"),
                       split: Optional[str] = Query(None, pattern="^(train|val|test)$"),
                       limit: int = Query(10, ge=1, le=100)) -> dict[str, Any]:
    df = _opportunities()
    df = df[(df["product_id"] == product) & (df["status"] == "RECOMMENDED")
            & (df["needs_human_review"] == 0) & df["propensity"].notna()]
    if split:
        df = df[df["split"] == split]
    ranked = df.sort_values(["propensity", "confidence", "customer_id"],
                            ascending=[False, False, True], na_position="last").head(limit)
    fields = ["customer_id", "region", "propensity", "confidence"]
    return {"product": product, "total": int(len(df)),
            "ranking": "Estimated interest, then confidence; recommended customers without review flags",
            "customers": [{k: _clean(row[k]) for k in fields} for _, row in ranked.iterrows()]}


def _business_product_rows(product: str) -> pd.DataFrame:
    """Use the same business filters for core and separately reported optional schemes."""
    core = _opportunities()
    if product not in C.OPTIONAL_PRODUCTS:
        return core[core["product_id"] == product].copy()
    import json
    rows = _optional()
    rows = rows[rows["product_id"] == product].copy()
    details = core[["customer_id", "region", "age", "income_band_ord"]].drop_duplicates("customer_id")
    rows = rows.merge(details, on="customer_id", how="left", validate="one_to_one")
    rows["needs_human_review"] = rows["result_json"].map(
        lambda raw: int(json.loads(raw).get("needs_human_review", False)))
    rows.loc[rows["emissions_status"] != "OK", "emissions_kg_co2e"] = float("nan")
    return rows


@app.get("/business/contacts")
def business_contacts(product: str = Query(..., pattern="^GP0[1-6]$"),
                      sort: str = Query("propensity", pattern="^(propensity|impact)$"),
                      split: Optional[str] = Query(None, pattern="^(train|val|test)$"),
                      limit: int = Query(20, ge=1, le=500)) -> dict[str, Any]:
    """Who to contact first: RECOMMENDED customers for one product (never ruled-out or review-flagged ones),
    ranked by likelihood of take-up or by expected kg CO2e avoided per year."""
    df = _business_product_rows(product)
    rec = df[(df["product_id"] == product) & (df["status"] == "RECOMMENDED") & (df["needs_human_review"] == 0)]
    if split:
        rec = rec[rec["split"] == split]
    rec = rec.assign(expected_kg_co2e_per_year=(rec["propensity"] * rec["emissions_kg_co2e"]).round(1))
    key = "propensity" if sort == "propensity" else "expected_kg_co2e_per_year"
    rec = rec.sort_values([key, "customer_id"], ascending=[False, True], na_position="last").head(limit)
    rows = [{"customer_id": r.customer_id, "region": r.region, "propensity": _clean(round(r.propensity, 4)),
             "confidence": _clean(round(r.confidence, 4)),
             "expected_kg_co2e_per_year": _clean(r.expected_kg_co2e_per_year)} for r in rec.itertuples()]
    return {"product": product, "sort": sort, "split": split or "all", "count": len(rows), "contacts": rows,
            "note": "Ranked suggestions for outreach, not eligibility decisions; eligibility is decided by the "
                    "bank's product criteria and approval process.", "impact_label": IMPACT_LABEL}


@app.get("/business/segments")
def business_segments(product: str = Query(..., pattern="^GP0[1-6]$"),
                      by: str = Query("region", pattern="^(region|age_band|income_band)$"),
                      split: Optional[str] = Query(None, pattern="^(train|val|test)$"),
                      top: int = Query(10, ge=1, le=50)) -> dict[str, Any]:
    df = _business_product_rows(product)
    df = df[(df["product_id"] == product) & (df["status"] != "RULED_OUT")]
    if split:
        df = df[df["split"] == split]
    if by == "age_band":
        key = pd.cut(df["age"], [0, 34.5, 54.5, 200], labels=["18-34", "35-54", "55+"]).astype(object)
    elif by == "income_band":
        key = df["income_band_ord"].map(INCOME_NAMES)
    else:
        key = df["region"]
    df = df.assign(segment=key.fillna("missing"),
                   expected_kg=(df["propensity"] * df["emissions_kg_co2e"]).where(df["status"] == "RECOMMENDED"))
    rows = []
    for seg, g in df.groupby("segment"):
        n_rec = int((g["status"] == "RECOMMENDED").sum())
        rows.append({"segment": seg, "eligible": int(len(g)), "recommended": n_rec,
                     "recommended_share": round(n_rec / len(g), 4),
                     "mean_propensity": _clean(round(g["propensity"].mean(), 4)),
                     "expected_kg_co2e_per_year": _clean(round(float(g["expected_kg"].sum(min_count=1)), 1))})
    rows.sort(key=lambda r: ((r["expected_kg_co2e_per_year"] if r["expected_kg_co2e_per_year"] is not None else -float("inf")), r["recommended"]), reverse=True)
    return {"product": product, "by": by, "split": split or "all", "segments_total": len(rows),
            "top_segments": rows[:top], "ranking": "by expected kg CO2e per year among RECOMMENDED customers",
            "impact_label": IMPACT_LABEL, "source": "artifacts/results.db (engine.recommender, P3)"}


def _with_memory(rec, memory: bool):
    if not memory:
        return rec, []
    from engine import memory as M
    return M.apply(rec)


@app.get("/customers/{customer_id}/recommendation")
def get_recommendation(customer_id: str, memory: bool = True) -> dict[str, Any]:
    rec, _ = _with_memory(_recommendation(customer_id), memory)
    return rec.model_dump(mode="json")


OPTIONAL_CSV = C.ROOT / "artifacts" / "optional_results.csv"


def _optional() -> pd.DataFrame:
    return _cached_file(OPTIONAL_CSV, pd.read_csv)


@app.get("/customers/{customer_id}/optional")
def get_optional(customer_id: str) -> dict[str, Any]:
    """Optional products (GP05, GP06): OpportunityResult objects, same contract as the required products.
    Kept apart from /recommendation so the required products' results never change."""
    import json
    rec = _recommendation(customer_id)                       # 404 for unknown customers
    df = _optional()
    rows = df[df["customer_id"] == rec.customer_id].sort_values("product_id")
    return {"customer_id": rec.customer_id, "data_cutoff": rec.data_cutoff.isoformat(),
            "opportunities": [json.loads(j) for j in rows["result_json"]],
            "eligibility_note": rec.eligibility_note}


@app.get("/business/optional")
def business_optional(split: Optional[str] = Query(None, pattern="^(train|val|test)$")) -> dict[str, Any]:
    """Headline numbers for the optional products. GP05 impact is never a number (fund holdings unknown)."""
    df = _optional()
    if split:
        df = df[df["split"] == split]
    out = {}
    for pid, g in df.groupby("product_id"):
        rec = g[g["status"] == "RECOMMENDED"]
        ok = rec[rec["emissions_status"] == "OK"]
        out[pid] = {
            "opportunity": C.OPTIONAL_PRODUCTS.get(pid),
            "status_counts": {k: int(v) for k, v in g["status"].value_counts().items()},
            "recommended": int(len(rec)),
            "expected_take_ups": _clean(round(float(rec["propensity"].sum()), 1)) if len(rec) else 0.0,
            "impact": {"emissions_kg_co2e_per_year": {
                # None (not 0) when no customer has an estimate: "not estimated" is not "zero impact"
                "expected": _clean(round(float((ok["propensity"] * ok["emissions_kg_co2e"]).sum()), 1)) if len(ok) else None,
                "max_potential": _clean(round(float(ok["emissions_kg_co2e"].sum()), 1)) if len(ok) else None,
                "customers_with_estimate": int(len(ok)),
                "customers_without_estimate": int(len(rec) - len(ok))}},
        }
    return {"split": split or "all", "products": out, "impact_label": IMPACT_LABEL,
            "note": "Optional products are reported separately from the required GP01-GP04 totals."}


class ResponseIn(BaseModel):
    product_id: str
    response: str


@app.post("/customers/{customer_id}/responses")
def post_response(customer_id: str, body: ResponseIn) -> dict[str, Any]:
    from engine import memory as M
    rec = _recommendation(customer_id)                       # 404 for unknown customers
    try:
        return M.record(rec.customer_id, body.product_id, body.response)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/customers/{customer_id}/responses")
def get_responses(customer_id: str) -> dict[str, Any]:
    from engine import memory as M
    rec = _recommendation(customer_id)
    return {"customer_id": rec.customer_id, "responses": M.history(rec.customer_id)}


@app.get("/customers/{customer_id}/memory")
def get_memory(customer_id: str) -> dict[str, Any]:
    """Show how the recommendation changes as memory builds (before vs after)."""
    from engine import memory as M
    raw = _recommendation(customer_id)
    adapted, changes = M.apply(raw)
    view = lambda r: [{"product_id": o.product_id, "status": o.status.value, "propensity": o.propensity,  # noqa: E731
                       "action": o.action} for o in r.opportunities]
    return {"customer_id": raw.customer_id, "responses": list(M.latest(raw.customer_id).values()),
            "before": view(raw), "after": view(adapted), "changes": changes,
            "rule": "Memory may reorder suggestions and withhold actions during a cool-down; it never changes "
                    "status, propensity, confidence, reason codes or impact."}


@app.get("/responses")
def list_responses(limit: int = Query(50, ge=1, le=1000)) -> dict[str, Any]:
    from engine import memory as M
    return {"responses": M.history(limit=limit)}



@app.get("/customers/{customer_id}/insights")
def get_insights(customer_id: str, use_llm: bool = True, memory: bool = True) -> dict[str, Any]:
    rec, _ = _with_memory(_recommendation(customer_id), memory)
    customer_id = rec.customer_id
    t0 = time.time()
    if use_llm:
        from llm.explain import explain
        insight = explain(rec).to_dict()
    else:
        from llm.templates import generate_template_response
        insight = {"response": generate_template_response(rec), "path": "template", "violations": [],
                   "error": None}
        insight["latency_ms"] = round((time.time() - t0) * 1000, 1)
    return {"customer_id": customer_id, "recommendation": rec.model_dump(mode="json"), "insight": insight}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
