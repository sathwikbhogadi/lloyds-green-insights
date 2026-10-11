"""
THE CONTRACT. Every component produces or consumes these objects.

  ML models      -> fill `propensity`, `confidence`, `reason_codes`
  Rules gate     -> fill `status`, `rule_out_codes`
  Carbon engine  -> fill `impact`
  Recommender    -> assembles one CustomerRecommendation per customer
  LLM layer      -> reads CustomerRecommendation ONLY, writes text
  API/dashboard  -> serve and display CustomerRecommendation

Freeze this in hour 1. Changing it later breaks four people's work.
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from contracts.reason_codes import (
    DATA_QUALITY_CODES, REASON_CODES, RULE_OUT_CODES,
)


class Opportunity(str, Enum):
    EV_FINANCE = "EV_FINANCE"        # GP01
    GREEN_HOME = "GREEN_HOME"        # GP02
    SOLAR_FINANCE = "SOLAR_FINANCE"  # GP03
    PAPERLESS = "PAPERLESS"          # GP04
    GREEN_INVESTMENTS = "GREEN_INVESTMENTS"  # GP05 (optional product)
    GREEN_LOANS = "GREEN_LOANS"              # GP06 (optional product)


PRODUCT_ID = {
    Opportunity.EV_FINANCE: "GP01",
    Opportunity.GREEN_HOME: "GP02",
    Opportunity.SOLAR_FINANCE: "GP03",
    Opportunity.PAPERLESS: "GP04",
    Opportunity.GREEN_INVESTMENTS: "GP05",
    Opportunity.GREEN_LOANS: "GP06",
}


class Status(str, Enum):
    RECOMMENDED = "RECOMMENDED"            # passed rules gate and above threshold
    NOT_RECOMMENDED = "NOT_RECOMMENDED"    # allowed, but propensity too low
    RULED_OUT = "RULED_OUT"                # data rules it out (FR7) - never shown as an offer
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"  # can't score it responsibly


class Evidence(BaseModel):
    """One observed fact behind a reason code. Shown in drill-down."""
    code: str                          # the reason/data-quality code it supports
    feature: str                       # e.g. "fuel_spend_12m"
    value: Optional[float | str]       # None = missing
    unit: Optional[str] = None         # e.g. "GBP", "miles/year"
    comparison: Optional[str] = None   # e.g. "top 12% of customers"
    source_table: str                  # e.g. "transactions"
    period_start: Optional[date] = None
    period_end: Optional[date] = None


class FactorRef(BaseModel):
    """An emissions factor or assumption used by the carbon engine."""
    activity: str
    value: float
    unit: str
    source: str


class ImpactEstimate(BaseModel):
    """Output of the deterministic carbon engine. Always an estimate."""
    metric: Literal["emissions_kg_co2e", "energy_kwh", "paper_sheets", "digital_adoption"]
    value: Optional[float]            # None when status != OK
    unit: str
    horizon: str = "per year"
    status: Literal["OK", "INSUFFICIENT_DATA", "NOT_APPLICABLE"]
    formula: str                      # human-readable formula actually applied
    inputs: dict[str, Any]            # the exact numbers fed into the formula
    factors: list[FactorRef] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    methodology: str = "GHG Protocol project-level avoided-emissions approach (baseline vs project scenario)"
    is_estimate: Literal[True] = True

    @model_validator(mode="after")
    def _value_matches_status(self):
        if self.status == "OK" and self.value is None:
            raise ValueError("status OK requires a value")
        if self.status != "OK" and self.value is not None:
            raise ValueError("value must be None unless status is OK")
        return self


class OpportunityResult(BaseModel):
    opportunity: Opportunity
    product_id: str
    status: Status
    propensity: Optional[float] = Field(default=None, ge=0, le=1)
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    reason_codes: list[str] = Field(default_factory=list)
    rule_out_codes: list[str] = Field(default_factory=list)
    data_quality_codes: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    impact: list[ImpactEstimate] = Field(default_factory=list)
    action: Optional[str] = None      # e.g. "Explore EV options"
    model_version: Optional[str] = None
    needs_human_review: bool = False  # e.g. conflicting signals

    @field_validator("reason_codes")
    @classmethod
    def _known_reason(cls, v):
        bad = [c for c in v if c not in REASON_CODES]
        if bad:
            raise ValueError(f"unknown reason codes: {bad}")
        return v

    @field_validator("rule_out_codes")
    @classmethod
    def _known_rule_out(cls, v):
        bad = [c for c in v if c not in RULE_OUT_CODES]
        if bad:
            raise ValueError(f"unknown rule-out codes: {bad}")
        return v

    @field_validator("data_quality_codes")
    @classmethod
    def _known_dq(cls, v):
        bad = [c for c in v if c not in DATA_QUALITY_CODES]
        if bad:
            raise ValueError(f"unknown data-quality codes: {bad}")
        return v

    @model_validator(mode="after")
    def _consistency(self):
        if self.product_id != PRODUCT_ID[self.opportunity]:
            raise ValueError("product_id does not match opportunity")
        if self.status == Status.RULED_OUT and not self.rule_out_codes:
            raise ValueError("RULED_OUT needs at least one rule_out_code")
        if self.status == Status.RULED_OUT and self.action:
            raise ValueError("a ruled-out product must not carry an action")
        if self.status == Status.RECOMMENDED and (self.propensity is None or self.confidence is None):
            raise ValueError("RECOMMENDED needs propensity and confidence")
        return self


class CustomerRecommendation(BaseModel):
    customer_id: str
    data_cutoff: date                       # last date covered by input data
    data_timestamps: dict[str, Optional[date]]  # latest record per source table
    generated_at: datetime
    opportunities: list[OpportunityResult]
    customer_data_quality_codes: list[str] = Field(default_factory=list)
    eligibility_note: str = (
        "Propensity is an estimate of interest, not financial eligibility. "
        "Eligibility is decided by the bank's product criteria and approval process."
    )
    memory_applied: bool = False            # optional extension, Section 8


# ---------- Example (also used as a fixture in tests) ----------
EXAMPLE = {
    "customer_id": "C10001",
    "data_cutoff": "2026-03-31",
    "data_timestamps": {"transactions": "2026-03-30", "energy_usage": "2026-03-01",
                        "vehicles": "2026-03-31", "digital_usage": "2026-03-01"},
    "generated_at": "2026-10-10T09:00:00",
    "opportunities": [{
        "opportunity": "EV_FINANCE", "product_id": "GP01", "status": "RECOMMENDED",
        "propensity": 0.84, "confidence": 0.87,
        "reason_codes": ["HIGH_FUEL_SPEND", "HIGH_ANNUAL_MILEAGE", "EXISTING_VEHICLE"],
        "evidence": [{"code": "HIGH_FUEL_SPEND", "feature": "fuel_spend_12m", "value": 2140.5,
                      "unit": "GBP", "comparison": "top 10% of customers",
                      "source_table": "transactions",
                      "period_start": "2025-04-01", "period_end": "2026-03-31"}],
        "impact": [{"metric": "emissions_kg_co2e", "value": 1630.0, "unit": "kg CO2e",
                    "status": "OK",
                    "formula": "miles * (litres_per_mile * petrol_factor - kwh_per_mile * grid_factor)",
                    "inputs": {"annual_miles": 11000}, "factors": [], "assumptions": []}],
        "action": "Explore EV options", "model_version": "gp01-lgbm-v1",
    }],
}

if __name__ == "__main__":
    rec = CustomerRecommendation.model_validate(EXAMPLE)
    print("Contract OK:", rec.customer_id, rec.opportunities[0].status.value)
