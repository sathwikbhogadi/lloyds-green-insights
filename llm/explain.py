"""
Main entry point: explain(rec) → CustomerInsight dict.

Flow:
  1. Build FACTS text from the CustomerRecommendation (facts.py)
  2. Call Gemini with structured output (client.py)
  3. Run grounding checks on the response (grounding.py)
  4. If checks fail → retry once, telling the model which rule it broke
  5. If retry fails or API errors → use template fallback (templates.py)
  6. Record which path was used: "llm", "llm_retry", or "template"
  7. Log latency, path, and any violations for the dashboard

The dashboard shows the path for transparency.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from contracts.schema import CustomerRecommendation
from llm.client import GeminiError, call_gemini
from llm.facts import build_facts
from llm.grounding import check, format_violations_for_retry
from llm.prompts import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from llm.templates import generate_template_response

logger = logging.getLogger(__name__)


class ExplainResult:
    """Wraps the LLM/template output with metadata."""

    def __init__(
        self,
        response: dict[str, Any],
        path: str,  # "llm", "llm_retry", or "template"
        latency_ms: float,
        violations: list | None = None,
        error: str | None = None,
    ):
        self.response = response
        self.path = path
        self.latency_ms = latency_ms
        self.violations = violations or []
        self.error = error

    def to_dict(self) -> dict[str, Any]:
        return {
            "response": self.response,
            "path": self.path,
            "latency_ms": round(self.latency_ms, 1),
            "violations": [str(v) for v in self.violations],
            "error": self.error,
        }


def explain(rec: CustomerRecommendation) -> ExplainResult:
    """
    Generate customer-facing insights for a CustomerRecommendation.

    This is the main public API for the LLM layer. It:
    1. Formats facts from the structured recommendation
    2. Calls Gemini for natural-language explanation
    3. Verifies the response against grounding rules
    4. Falls back to templates if needed

    Args:
        rec: A fully assembled CustomerRecommendation from the recommender.

    Returns:
        ExplainResult with the response dict, path used, and metadata.
    """
    start = time.monotonic()

    # Step 1: Build facts
    facts_text = build_facts(rec)
    user_prompt = build_user_prompt(facts_text)

    # Step 2: Try LLM
    try:
        response = call_gemini(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=RESPONSE_SCHEMA,
            facts_text=facts_text,
        )
    except (GeminiError, Exception) as exc:
        # API error → template fallback
        elapsed = (time.monotonic() - start) * 1000
        logger.warning("Gemini failed, using template: %s", exc)
        return ExplainResult(
            response=generate_template_response(rec),
            path="template",
            latency_ms=elapsed,
            error=str(exc),
        )

    # Step 3: Ground the response
    violations = check(response, rec, facts_text)

    if not violations:
        elapsed = (time.monotonic() - start) * 1000
        logger.info("LLM response grounded (%.0fms)", elapsed)
        return ExplainResult(
            response=response,
            path="llm",
            latency_ms=elapsed,
        )

    # Step 4: Retry once
    logger.warning(
        "Grounding failed (%d violations), retrying: %s",
        len(violations),
        [str(v) for v in violations],
    )
    retry_prompt = format_violations_for_retry(violations)

    try:
        response_retry = call_gemini(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=RESPONSE_SCHEMA,
            facts_text=facts_text,
            retry_prompt=retry_prompt,
        )
    except (GeminiError, Exception) as exc:
        elapsed = (time.monotonic() - start) * 1000
        logger.warning("Retry API failed, using template: %s", exc)
        return ExplainResult(
            response=generate_template_response(rec),
            path="template",
            latency_ms=elapsed,
            violations=violations,
            error=str(exc),
        )

    # Step 5: Check the retry
    violations_retry = check(response_retry, rec, facts_text)

    if not violations_retry:
        elapsed = (time.monotonic() - start) * 1000
        logger.info("LLM retry grounded (%.0fms)", elapsed)
        return ExplainResult(
            response=response_retry,
            path="llm_retry",
            latency_ms=elapsed,
            violations=violations,  # Record the first-attempt violations
        )

    # Step 6: Both attempts failed → template fallback
    elapsed = (time.monotonic() - start) * 1000
    logger.warning(
        "Retry also failed (%d violations), using template",
        len(violations_retry),
    )
    return ExplainResult(
        response=generate_template_response(rec),
        path="template",
        latency_ms=elapsed,
        violations=violations_retry,
        error="Both LLM attempts failed grounding checks",
    )


def explain_batch(
    recs: list[CustomerRecommendation],
) -> list[ExplainResult]:
    """
    Explain a batch of recommendations.

    Processes sequentially (Gemini has rate limits on free tier).
    """
    results = []
    for rec in recs:
        result = explain(rec)
        results.append(result)
    return results
