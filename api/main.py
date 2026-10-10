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

Run (from the repo root, after the rebuild in reports/ml/HANDOVER_P3.md):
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

import config as C

try:                                    # .env is optional; never required to start the API
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env", override=False)
except ImportError:                     # pragma: no cover
    pass

logger = logging.getLogger("api")
DATA_DIR = C.GENERATED_DIR
STATE: dict[str, Any] = {"ready": False, "error": None, "warmup_seconds": None}
REBUILD_HINT = "Run the rebuild in reports/ml/HANDOVER_P3.md (data -> features -> models -> scores) first."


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
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def _recommendation(customer_id: str):
    if not STATE["ready"]:
        raise HTTPException(503, f"Not ready: {STATE['error']}. {REBUILD_HINT}")
    from engine.recommender import recommend
    try:
        return recommend(customer_id)
    except KeyError:
        raise HTTPException(404, f"Unknown customer_id '{customer_id}'")


def _model_versions() -> dict[str, str]:
    try:
        s = pd.read_csv(C.ROOT / "artifacts" / "propensity_scores.csv", usecols=["product_id", "model_version"],
                        nrows=8)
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


@app.get("/customers/{customer_id}/recommendation")
def get_recommendation(customer_id: str) -> dict[str, Any]:
    return _recommendation(customer_id).model_dump(mode="json")


@app.get("/customers/{customer_id}/insights")
def get_insights(customer_id: str, use_llm: bool = True) -> dict[str, Any]:
    rec = _recommendation(customer_id)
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
