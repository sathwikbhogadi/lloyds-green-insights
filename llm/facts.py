"""
Turn a CustomerRecommendation into pre-formatted FACTS text for the LLM.

Design rule: every number is formatted HERE in Python, not by the LLM.
The LLM only copies these strings. This makes the fact-checker's job easy.

All formatting is UK-English: commas for thousands, GBP, kg CO2e, kWh.
"""
from __future__ import annotations

from typing import Optional

from contracts.reason_codes import describe
from contracts.schema import (
    CustomerRecommendation,
    ImpactEstimate,
    Opportunity,
    OpportunityResult,
    Status,
)

# Human-friendly product names
PRODUCT_NAMES = {
    Opportunity.EV_FINANCE: "EV Finance (electric vehicle loan)",
    Opportunity.GREEN_HOME: "Green Home Loan (home energy upgrades)",
    Opportunity.SOLAR_FINANCE: "Solar Finance (rooftop solar panels)",
    Opportunity.PAPERLESS: "Paperless Banking (digital statements)",
    Opportunity.GREEN_INVESTMENTS: "Green Investments (sustainable funds)",
    Opportunity.GREEN_LOANS: "Green Loans (borrowing for green purposes)",
}


def _fmt_number(value: float, unit: str) -> str:
    """Format a number for display: round sensibly, add commas."""
    if unit in ("kg CO2e", "kWh"):
        # Round to nearest 10 for large values, nearest 1 for small
        if abs(value) >= 100:
            rounded = round(value / 10) * 10
        else:
            rounded = round(value, 1)
        return f"{rounded:,.0f}" if rounded == int(rounded) else f"{rounded:,.1f}"
    elif unit == "GBP":
        return f"£{round(value):,}"
    elif unit in ("sheets", "paper sheets"):
        return f"{round(value):,}"
    elif unit == "miles/year":
        return f"{round(value):,}"
    else:
        if value == int(value):
            return f"{int(value):,}"
        return f"{value:,.1f}"


# energy_kwh means something different per product, so it is never described generically as "saved".
ENERGY_PHRASE = {
    "GP01": "kWh of electricity needed to charge the EV",
    "GP02": "kWh of energy saved",
    "GP03": "kWh of solar electricity generated and used at home",
}
ENERGY_METHOD = {
    "GP01": "Electricity needed is estimated from your annual mileage and a typical EV's kWh per mile.",
    "GP02": "Energy saved is estimated from typical savings for home energy upgrades applied to your energy use.",
    "GP03": "Solar electricity is estimated from a typical system size, your region's solar yield and how much "
            "of it a home typically uses.",
}
EMISSIONS_METHOD = {
    "GP01": "Estimated by comparing your current fuel emissions with EV charging emissions, using UK government "
            "(DESNZ) emission factors.",
    "GP02": "Estimated from potential reductions in gas and electricity use from home energy upgrades, using UK "
            "government (DESNZ) emission factors.",
    "GP03": "Estimated from your roof's expected solar generation displacing grid electricity, using UK government "
            "(DESNZ) emission factors and PVGIS solar yield data.",
    "GP04": "Estimated from the paper no longer printed, using a UK government (DESNZ) factor for paper.",
    "GP06": "Estimated as if the loan funds home energy upgrades, from potential reductions in your gas and "
            "electricity use, using UK government (DESNZ) emission factors.",
}
# Plain-English names for evidence features (never show raw column names to customers).
FEATURE_LABELS = {
    "spend_fuel_12m": "fuel spending", "annual_mileage": "annual mileage", "vehicle_age": "vehicle age",
    "elec_kwh_12m": "electricity use", "gas_kwh_12m": "gas use", "energy_spend_12m": "energy spending",
    "spend_home_improvement_12m": "home improvement spending", "digital_txn_mean": "online and mobile banking use",
    "branch_visits_mean": "branch visits", "paper_statements_last_month": "paper statements last month",
    "months_observed": "months of transaction history",
    "savings_investment_balance": "savings and investment balances", "shared_bike_trips_12m": "shared bike trips",
    "has_investments": "investments held", "has_personal_loan": "personal loan held",
    "has_credit_card": "credit card held", "sustainability_pref_ord": "sustainability preference",
}
SHORT_NAMES = {
    Opportunity.EV_FINANCE: "EV finance", Opportunity.GREEN_HOME: "a green home loan",
    Opportunity.SOLAR_FINANCE: "solar finance", Opportunity.PAPERLESS: "paperless banking",
    Opportunity.GREEN_INVESTMENTS: "green investments", Opportunity.GREEN_LOANS: "a green loan",
}


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_12m", "").replace("_", " "))


def value_with_unit(value: float, unit: str) -> str:
    """'£4,440 per year', '30,000 miles per year', '4,950 kWh per year', '12 transactions per month'."""
    base, _, per = unit.partition("/")
    if base == "GBP":
        text = f"£{round(value):,}"
    elif base in ("miles", "kWh"):
        text = f"{round(value):,} {base}"
    else:
        text = f"{_fmt_number(value, base)} {base}"
    return f"{text} per {per}" if per else text


def _impact_display(impact: ImpactEstimate, product_id: Optional[str] = None) -> str:
    """Turn one ImpactEstimate into a customer-friendly display string."""
    if impact.status == "INSUFFICIENT_DATA":
        # Name the missing inputs
        missing_items = []
        for k, v in impact.inputs.items():
            if v is None:
                missing_items.append(k.replace("_", " "))
        if missing_items:
            return f"Cannot be estimated: missing {', '.join(missing_items)}"
        return "Cannot be estimated: insufficient data"

    if impact.status == "NOT_APPLICABLE":
        return "Not applicable"

    # Status is OK
    formatted = _fmt_number(impact.value, impact.unit)

    if impact.metric == "emissions_kg_co2e":
        return f"About {formatted} kg CO2e avoided {impact.horizon} (estimate)"
    elif impact.metric == "energy_kwh":
        return f"About {formatted} {ENERGY_PHRASE.get(product_id, 'kWh')} {impact.horizon} (estimate)"
    elif impact.metric == "paper_sheets":
        return f"About {formatted} paper sheets avoided {impact.horizon} (estimate)"
    elif impact.metric == "digital_adoption":
        return f"Switch to digital statements (not a carbon reduction)"
    else:
        return f"About {formatted} {impact.unit} {impact.horizon} (estimate)"


def _method_sentence(impact: ImpactEstimate, product_id: Optional[str] = None) -> Optional[str]:
    """Build the method sentence from an ImpactEstimate."""
    if impact.status != "OK":
        return None

    if impact.metric == "emissions_kg_co2e" and product_id in EMISSIONS_METHOD:
        return EMISSIONS_METHOD[product_id]
    if impact.metric == "emissions_kg_co2e":
        if "petrol" in impact.formula.lower() or "diesel" in impact.formula.lower() or "fuel" in impact.formula.lower():
            return (
                "Estimated by comparing current fuel emissions with EV charging emissions, "
                "using UK government (DESNZ) emission factors."
            )
        elif "solar" in impact.formula.lower():
            return (
                "Estimated from your roof's expected solar generation displacing grid electricity, "
                "using UK government (DESNZ) emission factors and PVGIS solar yield data."
            )
        elif "gas" in impact.formula.lower() or "home" in impact.formula.lower():
            return (
                "Estimated from potential reductions in gas and electricity use from home energy upgrades, "
                "using UK government (DESNZ) emission factors."
            )
        else:
            return (
                "Estimated using UK government (DESNZ) emission factors "
                "under the GHG Protocol avoided-emissions approach."
            )

    elif impact.metric == "energy_kwh":
        return ENERGY_METHOD.get(product_id, "Estimated from expected changes in energy consumption.")

    elif impact.metric == "paper_sheets":
        return (
            "Estimated from the number of paper statements currently received, "
            "based on an average of 3 sheets per statement."
        )

    elif impact.metric == "digital_adoption":
        return None  # digital adoption has no carbon method

    return None


def _evidence_sentences(opp: OpportunityResult) -> list[str]:
    """Turn evidence items into human-readable sentences."""
    sentences = []
    for ev in opp.evidence:
        code_text = describe(ev.code)
        parts = [code_text]
        if isinstance(ev.value, (int, float)) and ev.unit:
            parts.append(f"({value_with_unit(ev.value, ev.unit)})")
        if ev.comparison:
            parts.append(f"— {ev.comparison}")
        sentences.append(" ".join(parts))
    return sentences


def build_facts(rec: CustomerRecommendation) -> str:
    """
    Build the complete FACTS block that goes into the LLM user prompt.

    Returns a plain-text string ready to inject into the prompt template.
    Also returns a FactsMetadata object containing all numbers and actions
    for the fact-checker to verify against.
    """
    lines = [f"Customer data covers activity up to {rec.data_cutoff.isoformat()}."]
    lines.append("")

    for opp in rec.opportunities:
        product_name = PRODUCT_NAMES.get(opp.opportunity, opp.opportunity.value)
        lines.append(f"PRODUCT: {product_name}  [{opp.opportunity.value}]")
        lines.append(f"STATUS: {opp.status.value}")

        # Reason sentences
        if opp.reason_codes:
            reason_texts = [describe(c) for c in opp.reason_codes]
            lines.append("WHY (reasons): " + " | ".join(reason_texts))
        else:
            lines.append("WHY (reasons): none")

        # Evidence
        ev_sentences = _evidence_sentences(opp)
        if ev_sentences:
            lines.append("EVIDENCE: " + " | ".join(ev_sentences))
        else:
            lines.append("EVIDENCE: none")

        # Impact
        impact_displays = []
        method_notes = []
        for imp in opp.impact:
            impact_displays.append(_impact_display(imp, opp.product_id))
            mn = _method_sentence(imp, opp.product_id)
            if mn:
                method_notes.append(mn)

        if impact_displays:
            lines.append("ESTIMATED IMPACT: " + " | ".join(impact_displays))
        else:
            lines.append("ESTIMATED IMPACT: none")

        if method_notes:
            lines.append("METHOD: " + " | ".join(method_notes))
        else:
            lines.append("METHOD: none")

        # Rule-outs
        if opp.rule_out_codes:
            rule_out_texts = [describe(c) for c in opp.rule_out_codes]
            lines.append("RULED OUT BECAUSE: " + " | ".join(rule_out_texts))
        else:
            lines.append("RULED OUT BECAUSE: none")

        # Data quality
        if opp.data_quality_codes:
            dq_texts = [describe(c) for c in opp.data_quality_codes]
            lines.append("DATA ISSUES: " + " | ".join(dq_texts))
        else:
            lines.append("DATA ISSUES: none")

        # Human review
        lines.append(f"NEEDS HUMAN REVIEW: {'yes' if opp.needs_human_review else 'no'}")

        # Action
        lines.append(f"ACTION TEXT: {opp.action or 'none'}")
        lines.append("")

    lines.append(f"ELIGIBILITY NOTE: {rec.eligibility_note}")

    return "\n".join(lines)


def extract_facts_numbers(facts_text: str) -> set[str]:
    """
    Pull every number from the FACTS text for the fact-checker.
    Returns them as strings after removing commas and £ signs.
    """
    import re
    # Match numbers that may have commas, decimals, £ prefix
    # a decimal point counts only when digits follow it, so a full stop ending a sentence
    # ("... about £3,200.") is not read as part of the number
    raw = re.findall(r"£?\d[\d,]*(?:\.\d+)?", facts_text)
    cleaned = set()
    for r in raw:
        s = r.replace("£", "").replace(",", "")
        if s:
            cleaned.add(s)
    return cleaned


def extract_facts_actions(rec: CustomerRecommendation) -> dict[str, Optional[str]]:
    """Map opportunity name -> action text (or None) for fact-checker."""
    return {
        opp.opportunity.value: opp.action
        for opp in rec.opportunities
    }
