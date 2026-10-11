"""
Fixed-text fallback templates.

Used when:
- The LLM fails grounding checks twice.
- The Gemini API errors or times out.
- No API key is configured.

These are always correct (they copy directly from the contract) but
less natural than LLM output. The dashboard shows which path was used
for transparency.
"""
from __future__ import annotations

from contracts.reason_codes import describe
from contracts.schema import (
    CustomerRecommendation,
    OpportunityResult,
    Status,
)
from llm.facts import (PRODUCT_NAMES, SHORT_NAMES, _impact_display, _method_sentence, feature_label,
                       value_with_unit)


def generate_template_response(rec: CustomerRecommendation) -> dict:
    """
    Build a deterministic, always-correct response from the contract.

    Returns the same JSON structure as the Gemini response schema.
    """
    insights = []
    not_suggested = []

    for opp in rec.opportunities:
        if opp.status == Status.NOT_RECOMMENDED:
            # Not mentioned at all
            continue

        if opp.status == Status.RULED_OUT:
            # Goes to not_suggested with reason
            rule_out_texts = [describe(c) for c in opp.rule_out_codes]
            not_suggested.append({
                "opportunity": opp.opportunity.value,
                "reason": " ".join(rule_out_texts) if rule_out_texts else "This product is not suitable based on your current information.",
            })
            continue

        if opp.status == Status.INSUFFICIENT_DATA:
            # Goes to not_suggested
            dq_texts = [describe(c) for c in opp.data_quality_codes]
            not_suggested.append({
                "opportunity": opp.opportunity.value,
                "reason": "We do not have enough information to assess this. "
                          + (" ".join(dq_texts) if dq_texts else ""),
            })
            continue

        # Status is RECOMMENDED
        insight = _build_recommended_insight(opp)
        insights.append(insight)

    return {
        "insights": insights,
        "not_suggested": not_suggested,
        "eligibility_note": rec.eligibility_note,
    }


def _build_recommended_insight(opp: OpportunityResult) -> dict:
    """Build a template insight for a RECOMMENDED product."""
    product_name = PRODUCT_NAMES.get(opp.opportunity, opp.opportunity.value)

    # Headline
    headline = _template_headline(opp)

    # Explanation from reason codes
    reason_texts = [describe(c) for c in opp.reason_codes]
    explanation = _template_explanation(SHORT_NAMES.get(opp.opportunity, product_name), reason_texts,
                                        opp.evidence)

    # Impact
    impact_text = None
    method_note = None
    if opp.impact:
        impact_displays = [_impact_display(imp, opp.product_id) for imp in opp.impact]
        impact_text = ". ".join(d.rstrip(".") for d in impact_displays) + "."
        methods = [m for m in (_method_sentence(imp, opp.product_id) for imp in opp.impact) if m]
        method_note = " ".join(methods) if methods else None

    # Caveats
    caveats = []
    for code in opp.data_quality_codes:
        caveats.append(describe(code))
    if opp.needs_human_review:
        caveats.append(
            "A member of our team will review this before anything is suggested to you."
        )

    # Action (None if human review needed)
    action = opp.action if not opp.needs_human_review else None

    return {
        "opportunity": opp.opportunity.value,
        "headline": headline,
        "explanation": explanation,
        "impact_text": impact_text,
        "method_note": method_note,
        "caveats": caveats,
        "action": action,
    }


def _template_headline(opp: OpportunityResult) -> str:
    """Generate a safe, fixed headline."""
    headlines = {
        "EV_FINANCE": "Switching to an electric vehicle could work for you",
        "GREEN_HOME": "Home energy upgrades may help reduce your bills",
        "SOLAR_FINANCE": "Solar panels could be a good fit for your home",
        "PAPERLESS": "Going paperless is a simple step you could take",
        "GREEN_INVESTMENTS": "Green investments could suit your savings goals",
        "GREEN_LOANS": "A green loan could help fund your next green project",
    }
    return headlines.get(opp.opportunity.value, "A green option to consider")


def _template_explanation(
    product_name: str,
    reason_texts: list[str],
    evidence: list,
) -> str:
    """Build a templated explanation from reasons and evidence."""
    parts = [f"Based on your banking activity, {product_name} may be worth considering."]

    if reason_texts:
        parts.append(" ".join(reason_texts[:3]))  # Use up to 3 reasons

    # Add evidence values
    for ev in evidence[:2]:  # Up to 2 evidence items
        if isinstance(ev.value, (int, float)) and ev.unit:
            parts.append(f"Your {feature_label(ev.feature)} is {value_with_unit(ev.value, ev.unit)}.")
            if ev.comparison:
                parts[-1] = parts[-1][:-1] + f", which is {ev.comparison}."

    return " ".join(parts)
