"""
engine.rules_gate — FR7 deterministic eligibility rules.

The gate runs BEFORE scoring and is never overridden by a model: a RULED_OUT
product is never shown as an offer. Rules (approved decision table):

  GP01 EV_FINANCE
    fuel_type == "electric" AND NOT conflict  -> RULED_OUT  ALREADY_EV_OWNER
    fuel_type == "electric" AND conflict      -> NOT ruled out, needs_human_review
                                                 (DQ code CONFLICT_EV_WITH_FUEL_SPEND)
    holds_gp01                                -> RULED_OUT  ALREADY_HOLDS_PRODUCT
    no vehicle / fuel_type "none"             -> NOT ruled out (ML scores low
                                                 propensity; no data problem)
  GP02 GREEN_HOME
    home_owner == 0                           -> RULED_OUT  NOT_HOME_OWNER
    holds_gp02                                -> RULED_OUT  ALREADY_HOLDS_PRODUCT
  GP03 SOLAR_FINANCE
    home_owner == 0                           -> RULED_OUT  NOT_HOME_OWNER
    has_solar_pv == 1                         -> RULED_OUT  EXISTING_SOLAR
    holds_gp03                                -> RULED_OUT  ALREADY_HOLDS_PRODUCT
                                                 + EXISTING_SOLAR
  GP04 PAPERLESS
    paper_statements_last_month == 0          -> RULED_OUT  ALREADY_PAPERLESS
    NaN (no digital_usage rows)               -> NOT ruled out (unknown, not no)

All codes are validated against contracts/reason_codes.py. NaN is never
treated as a rule-out. Every rule_out code is collected (a customer can
trigger several), and needs_human_review is set for the EV conflict.

Run: python -m engine.rules_gate     (walks one standin customer through GP01-4)
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.reason_codes import RULE_OUT_CODES  # noqa: E402
from contracts.schema import Opportunity  # noqa: E402

PRODUCTS = ["GP01", "GP02", "GP03", "GP04"]
OPPORTUNITY_OF = {
    "GP01": Opportunity.EV_FINANCE,
    "GP02": Opportunity.GREEN_HOME,
    "GP03": Opportunity.SOLAR_FINANCE,
    "GP04": Opportunity.PAPERLESS,
}


@dataclass
class GateVerdict:
    product_id: str
    opportunity: Opportunity
    ruled_out: bool
    rule_out_codes: list[str] = field(default_factory=list)
    needs_human_review: bool = False
    data_quality_codes: list[str] = field(default_factory=list)
    note: str = ""


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, str):
        v = v.strip()
        if v == "" or v.lower() == "nan":
            return None
        try:
            v = float(v)
        except ValueError:
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _is(v: Any, one: int) -> bool:
    n = _num(v)
    return n is not None and int(n) == one


def _txt(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    return s if s and s.lower() != "nan" else None


def data_quality_codes(facts) -> list[str]:
    """DQ codes implied by the flag_* columns (all products)."""
    codes: list[str] = []
    if _is(facts.get("flag_missing_energy"), 1):
        codes.append("MISSING_ENERGY_DATA")
    if _is(facts.get("flag_missing_mileage"), 1):
        codes.append("MISSING_MILEAGE")
    if _is(facts.get("flag_missing_pref"), 1):
        codes.append("MISSING_SUSTAINABILITY_PREFERENCE")
    if _is(facts.get("flag_thin_history"), 1):
        codes.append("THIN_TRANSACTION_HISTORY")
    if _is(facts.get("flag_conflict_ev_fuel"), 1):
        codes.append("CONFLICT_EV_WITH_FUEL_SPEND")
    if _is(facts.get("flag_missing_demographics"), 1):
        codes.append("MISSING_DEMOGRAPHICS")
    return codes


def _check(codes: list[str]) -> None:
    bad = [c for c in codes if c not in RULE_OUT_CODES]
    if bad:
        raise ValueError(f"gate produced unknown rule_out codes: {bad}")


def rules_gate(product_id: str, facts) -> GateVerdict:
    """Apply FR7 rules for one product. Pure function of facts."""
    if product_id not in PRODUCTS:
        raise ValueError(f"unknown product_id '{product_id}'; expected one of {PRODUCTS}")
    codes: list[str] = []
    review = False
    notes: list[str] = []
    dq = data_quality_codes(facts)

    if product_id == "GP01":
        fuel = _txt(facts.get("fuel_type")) or "none"
        conflict = _is(facts.get("flag_conflict_ev_fuel"), 1)
        if fuel == "electric":
            if conflict:
                review = True
                notes.append("EV recorded with >= GBP50 fuel spend; human "
                             "review before any messaging.")
            else:
                codes.append("ALREADY_EV_OWNER")
        if _is(facts.get("holds_gp01"), 1):
            codes.append("ALREADY_HOLDS_PRODUCT")
        if fuel == "none" or not _is(facts.get("has_vehicle"), 1):
            notes.append("No vehicle: not ruled out; propensity handles it.")

    elif product_id == "GP02":
        if _num(facts.get("home_owner")) == 0:
            codes.append("NOT_HOME_OWNER")
        if _is(facts.get("holds_gp02"), 1):
            codes.append("ALREADY_HOLDS_PRODUCT")

    elif product_id == "GP03":
        if _num(facts.get("home_owner")) == 0:
            codes.append("NOT_HOME_OWNER")
        if _is(facts.get("has_solar_pv"), 1):
            codes.append("EXISTING_SOLAR")
        if _is(facts.get("holds_gp03"), 1):
            codes.append("ALREADY_HOLDS_PRODUCT")
            if "EXISTING_SOLAR" not in codes:
                codes.append("EXISTING_SOLAR")
                notes.append("Holding GP03 implies the panels exist.")

    elif product_id == "GP04":
        last = _num(facts.get("paper_statements_last_month"))
        if last == 0:
            codes.append("ALREADY_PAPERLESS")
        elif last is None:
            notes.append("No digital_usage rows; paperless status unknown, "
                         "not ruled out.")

    _check(codes)
    # de-duplicate, keep order
    seen: list[str] = []
    for c in codes:
        if c not in seen:
            seen.append(c)
    return GateVerdict(
        product_id=product_id,
        opportunity=OPPORTUNITY_OF[product_id],
        ruled_out=bool(seen),
        rule_out_codes=seen,
        needs_human_review=review,
        data_quality_codes=dq,
        note="; ".join(notes),
    )


def gate_all(facts) -> dict[str, GateVerdict]:
    """Run the gate for all four products."""
    return {p: rules_gate(p, facts) for p in PRODUCTS}


def main() -> None:
    from engine.standins import build_frame
    frame = build_frame()
    cid = frame.customer_ids[0]
    facts = frame.facts(cid)
    print(f"Gate walk-through for {cid} (source={frame.source}):")
    for p, v in gate_all(facts).items():
        state = "RULED_OUT" if v.ruled_out else "PASS"
        print(f"  {p} {state:10s} codes={v.rule_out_codes} "
              f"review={v.needs_human_review} dq={v.data_quality_codes}")
        if v.note:
            print(f"       note: {v.note}")


if __name__ == "__main__":
    main()
