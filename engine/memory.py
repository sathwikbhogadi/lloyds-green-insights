"""
Customer memory (optional extension): remembers each customer's responses to suggestions and uses them to
adapt LATER recommendations, without ever overriding the models, the rules gate or the carbon engine.

Stored per customer and product: response in {"interested", "not_now", "not_interested"} with a timestamp,
in artifacts/memory.db (SQLite; created on first use).

What memory may change:
  - ORDER: products the customer said they are interested in move to the top.
  - COOL-DOWN: after "not_now" (30 days) or "not_interested" (180 days) the product's action is withheld,
    so the customer is not asked again too soon.
What memory never changes: status (eligibility/rule-outs), propensity, confidence, reason codes, evidence,
data-quality codes, impact. A ruled-out product stays ruled out whatever the customer said.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import config as C
from contracts.schema import CustomerRecommendation, Status

DB_PATH = C.ROOT / "artifacts" / "memory.db"
RESPONSES = ("interested", "not_now", "not_interested")
COOL_DOWN = {"not_now": timedelta(days=30), "not_interested": timedelta(days=180)}
PRODUCTS = ("GP01", "GP02", "GP03", "GP04")


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS responses (customer_id TEXT NOT NULL, product_id TEXT NOT NULL, "
                "response TEXT NOT NULL, created_at TEXT NOT NULL)")
    return con


def record(customer_id: str, product_id: str, response: str, when: Optional[datetime] = None,
           path: Optional[Path] = None) -> dict:
    if response not in RESPONSES:
        raise ValueError(f"response must be one of {RESPONSES}")
    if product_id not in PRODUCTS:
        raise ValueError(f"product_id must be one of {PRODUCTS}")
    row = (customer_id, product_id, response, (when or datetime.now()).isoformat(timespec="seconds"))
    with _connect(path) as con:
        con.execute("INSERT INTO responses VALUES (?, ?, ?, ?)", row)
    return dict(zip(("customer_id", "product_id", "response", "created_at"), row))


def history(customer_id: Optional[str] = None, path: Optional[Path] = None, limit: int = 1000) -> list[dict]:
    if not Path(path or DB_PATH).exists():          # reading never creates the database
        return []
    q, args = "SELECT customer_id, product_id, response, created_at FROM responses", ()
    if customer_id:
        q, args = q + " WHERE customer_id = ?", (customer_id,)
    with _connect(path) as con:
        rows = con.execute(q + " ORDER BY created_at DESC, rowid DESC LIMIT ?", (*args, limit)).fetchall()
    return [dict(zip(("customer_id", "product_id", "response", "created_at"), r)) for r in rows]


def latest(customer_id: str, path: Optional[Path] = None) -> dict[str, dict]:
    """Most recent response per product."""
    out: dict[str, dict] = {}
    for r in history(customer_id, path):
        out.setdefault(r["product_id"], r)
    return out


def apply(rec: CustomerRecommendation, now: Optional[datetime] = None,
          path: Optional[Path] = None) -> tuple[CustomerRecommendation, list[dict]]:
    """Return (adapted recommendation, list of changes made). Never touches status/propensity/impact."""
    mem = latest(rec.customer_id, path)
    if not mem:
        return rec, []
    now = now or datetime.now()
    changes, opps = [], []
    for o in rec.opportunities:
        m = mem.get(o.product_id)
        if m and m["response"] in COOL_DOWN and o.action:
            until = datetime.fromisoformat(m["created_at"]) + COOL_DOWN[m["response"]]
            if now < until:
                changes.append({"product_id": o.product_id, "change": "action withheld (cool-down)",
                                "because": m["response"], "until": until.date().isoformat()})
                o = o.model_copy(update={"action": None})
        opps.append(o)

    def rank(o):
        m = mem.get(o.product_id)
        interested = bool(m and m["response"] == "interested" and o.status == Status.RECOMMENDED)
        cooled = bool(m and m["response"] in COOL_DOWN)
        return (0 if interested else 2 if cooled else 1)

    reordered = sorted(opps, key=rank)                     # stable: original order kept within each group
    if [o.product_id for o in reordered] != [o.product_id for o in rec.opportunities]:
        changes.append({"change": "order", "before": [o.product_id for o in rec.opportunities],
                        "after": [o.product_id for o in reordered]})
    for o in reordered:
        m = mem.get(o.product_id)
        if m and m["response"] == "interested" and o.status == Status.RECOMMENDED:
            changes.append({"product_id": o.product_id, "change": "prioritised", "because": "interested"})
    return rec.model_copy(update={"opportunities": reordered, "memory_applied": True}), changes
