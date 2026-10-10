"""
Grounding checker — verifies every LLM response against the FACTS.

This is real code, not a prompt instruction. It runs on every LLM response
and returns a list of violations. If any violation is found, the response
is rejected and either retried or replaced with a template.

Checks:
1. Numbers: every number in the output must exist in FACTS.
2. Products: no unknown opportunities; no NOT_RECOMMENDED products shown.
3. Ruled-out / insufficient-data products must not have an action or appear
   as an offer in insights.
4. Actions must match FACTS exactly.
5. Banned words: approved, pre-approved, eligible, qualify/qualifies,
   guaranteed, "% chance", "likely to".
6. Estimate label: any impact shown must include its method note.
7. Missing caveats: products with data issues or human review need caveats.
8. Bad JSON: response must parse and match the schema.
"""
from __future__ import annotations

import re
from typing import Any

from contracts.schema import CustomerRecommendation, Status


class GroundingViolation:
    """One failed check."""
    def __init__(self, rule: int, detail: str):
        self.rule = rule
        self.detail = detail

    def __repr__(self) -> str:
        return f"Rule {self.rule}: {self.detail}"


def check(
    response: dict[str, Any],
    rec: CustomerRecommendation,
    facts_text: str,
) -> list[GroundingViolation]:
    """
    Run all grounding checks on a parsed LLM response.

    Args:
        response: Parsed JSON from Gemini.
        rec: The original CustomerRecommendation.
        facts_text: The FACTS text that was sent to the LLM.

    Returns:
        List of violations. Empty = response is grounded.
    """
    violations: list[GroundingViolation] = []

    # Build lookup tables from the recommendation
    opp_statuses = {opp.opportunity.value: opp.status for opp in rec.opportunities}
    opp_actions = {opp.opportunity.value: opp.action for opp in rec.opportunities}
    opp_dq_codes = {opp.opportunity.value: opp.data_quality_codes for opp in rec.opportunities}
    opp_human_review = {opp.opportunity.value: opp.needs_human_review for opp in rec.opportunities}
    known_opportunities = set(opp_statuses.keys())

    # Extract all numbers from FACTS
    facts_numbers = _extract_numbers(facts_text)

    # ---------- Check 8: Basic structure ----------
    if not isinstance(response, dict):
        violations.append(GroundingViolation(8, "Response is not a JSON object"))
        return violations  # Can't check anything else

    insights = response.get("insights", [])
    not_suggested = response.get("not_suggested", [])

    if not isinstance(insights, list):
        violations.append(GroundingViolation(8, "'insights' is not a list"))
        return violations

    if not isinstance(not_suggested, list):
        violations.append(GroundingViolation(8, "'not_suggested' is not a list"))
        return violations

    if "eligibility_note" not in response:
        violations.append(GroundingViolation(8, "Missing 'eligibility_note'"))

    # ---------- Check all insights ----------
    for idx, insight in enumerate(insights):
        opp_name = insight.get("opportunity", "UNKNOWN")

        # Check 2: Unknown opportunity
        if opp_name not in known_opportunities:
            violations.append(GroundingViolation(
                2, f"Insight #{idx}: unknown opportunity '{opp_name}'"
            ))
            continue

        status = opp_statuses.get(opp_name)

        # Check 2: NOT_RECOMMENDED should not appear
        if status == Status.NOT_RECOMMENDED:
            violations.append(GroundingViolation(
                2, f"Insight #{idx}: '{opp_name}' has status NOT_RECOMMENDED but appears in insights"
            ))

        # Check 3: RULED_OUT must not appear as an offer in insights
        if status == Status.RULED_OUT:
            action = insight.get("action")
            if action is not None:
                violations.append(GroundingViolation(
                    3, f"Insight #{idx}: RULED_OUT product '{opp_name}' has an action"
                ))

        # Check 4: Action text must match FACTS exactly
        expected_action = opp_actions.get(opp_name)
        actual_action = insight.get("action")
        if actual_action is not None and expected_action is not None:
            if actual_action.strip() != expected_action.strip():
                violations.append(GroundingViolation(
                    4, f"Insight #{idx}: action '{actual_action}' doesn't match FACTS '{expected_action}'"
                ))
        elif actual_action is not None and expected_action is None:
            violations.append(GroundingViolation(
                4, f"Insight #{idx}: has action but FACTS says none"
            ))

        # Check 3: Products needing human review should not have action
        if opp_human_review.get(opp_name, False) and actual_action is not None:
            violations.append(GroundingViolation(
                3, f"Insight #{idx}: '{opp_name}' needs human review but has an action"
            ))

        # Check 1: Numbers in the output must exist in FACTS
        text_to_check = " ".join([
            insight.get("explanation", ""),
            insight.get("impact_text", "") or "",
            insight.get("headline", ""),
        ])
        output_numbers = _extract_numbers(text_to_check)
        for num in output_numbers:
            if num not in facts_numbers:
                violations.append(GroundingViolation(
                    1, f"Insight #{idx}: number '{num}' not found in FACTS"
                ))

        # Check 5: Banned words
        full_text = " ".join([
            insight.get("headline", ""),
            insight.get("explanation", ""),
            insight.get("impact_text", "") or "",
        ] + (insight.get("caveats", []) or []))
        _check_banned_words(full_text, f"insight #{idx}", violations)

        # Check 6: Impact shown without method note
        if insight.get("impact_text") and not insight.get("method_note"):
            # Only flag if the impact is an actual estimate, not "cannot be estimated"
            impact_text = insight.get("impact_text", "")
            if "cannot be estimated" not in impact_text.lower() and "not applicable" not in impact_text.lower():
                violations.append(GroundingViolation(
                    6, f"Insight #{idx}: impact shown without method_note"
                ))

        # Check 7: Missing caveats for data-issue or human-review products
        dq_codes = opp_dq_codes.get(opp_name, [])
        needs_review = opp_human_review.get(opp_name, False)
        caveats = insight.get("caveats", [])

        if (dq_codes or needs_review) and not caveats:
            violations.append(GroundingViolation(
                7, f"Insight #{idx}: '{opp_name}' has data issues or needs review but caveats is empty"
            ))

    # ---------- Check not_suggested entries ----------
    for idx, ns in enumerate(not_suggested):
        opp_name = ns.get("opportunity", "UNKNOWN")
        if opp_name not in known_opportunities:
            violations.append(GroundingViolation(
                2, f"not_suggested #{idx}: unknown opportunity '{opp_name}'"
            ))

    # ---------- Check 5: Banned words in eligibility_note ----------
    elig_note = response.get("eligibility_note", "")
    _check_banned_words(elig_note, "eligibility_note", violations)

    return violations


BANNED_PATTERNS = [
    r"\bapproved\b",
    r"\bpre-approved\b",
    r"\beligible\b",
    r"\bqualif(?:y|ies|ied)\b",
    r"\bguaranteed\b",
    r"\b\d+\s*%\s*chance\b",
    r"\blikely to\b",
]
_BANNED_RE = re.compile("|".join(BANNED_PATTERNS), re.IGNORECASE)


def _check_banned_words(text: str, location: str, violations: list[GroundingViolation]):
    """Check for banned words/phrases in a text."""
    matches = _BANNED_RE.findall(text)
    for match in matches:
        violations.append(GroundingViolation(
            5, f"{location}: banned word/phrase '{match}'"
        ))


def _extract_numbers(text: str) -> set[str]:
    """
    Extract all numbers from text, normalised (no commas, no £).
    E.g. "£2,140" → {"2140"}, "1,630 kg" → {"1630"}.
    """
    # a decimal point counts only when digits follow it, so a full stop ending a sentence
    # ("... about £3,200.") is not read as part of the number
    raw = re.findall(r"£?\d[\d,]*(?:\.\d+)?", text)
    cleaned = set()
    for r in raw:
        s = r.replace("£", "").replace(",", "")
        if s and s != ".":
            cleaned.add(s)
    return cleaned


def format_violations_for_retry(violations: list[GroundingViolation]) -> str:
    """Format violations into a correction prompt for the LLM retry."""
    lines = ["Your previous response had the following issues:"]
    for v in violations:
        lines.append(f"- Rule {v.rule}: {v.detail}")
    lines.append("")
    lines.append("Please fix these issues and return corrected JSON.")
    return "\n".join(lines)
