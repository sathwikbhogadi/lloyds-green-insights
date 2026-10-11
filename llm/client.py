"""
Gemini API client with lazy initialisation, caching, timeout, and logging.

Design rules:
- Never create the client at import time (the API key might not be set yet).
- Any error → caught and logged; caller falls back to templates.
- Cache by hash of the facts text: same input = no new API call.
- Log latency, token counts, retries and fallbacks (system performance is judged).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------- Cache ----------
_cache: dict[str, dict[str, Any]] = {}

# ---------- Lazy client ----------
_client = None
_model_name: str = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"


def _get_client():
    """Lazily create the Gemini client. Raises if no API key."""
    global _client
    if _client is not None:
        return _client

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No Gemini API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY in .env"
        )

    from google import genai
    from google.genai import types
    _client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))
    logger.info("Gemini client initialised (model: %s)", _model_name)
    return _client


def _cache_key(facts_text: str) -> str:
    """Hash of the facts text for cache lookup."""
    return hashlib.sha256(facts_text.encode("utf-8")).hexdigest()[:16]


def call_gemini(
    system_prompt: str,
    user_prompt: str,
    response_schema: dict,
    facts_text: str,
    *,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    timeout_seconds: float = 30.0,
    retry_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """
    Call Gemini and return the parsed JSON response.

    Args:
        system_prompt: The system instruction.
        user_prompt: The user message (FACTS + TASK).
        response_schema: JSON schema for structured output.
        facts_text: Raw facts text (used for cache key).
        temperature: Sampling temperature.
        max_output_tokens: Max response length.
        timeout_seconds: API call timeout.
        retry_prompt: If set, this is a retry — append this to the user prompt.

    Returns:
        Parsed JSON dict from the model response.

    Raises:
        GeminiError: On any API, parsing, or timeout error.
    """
    # Check cache (skip on retry)
    key = _cache_key(facts_text)
    if retry_prompt is None and key in _cache:
        logger.info("Cache hit for facts hash %s", key)
        return _cache[key]

    client = _get_client()

    # Build the prompt
    full_user_prompt = user_prompt
    if retry_prompt:
        full_user_prompt += f"\n\nCORRECTION NEEDED:\n{retry_prompt}"

    from google.genai import types

    start = time.monotonic()
    try:
        response = client.models.generate_content(
            model=_model_name,
            contents=full_user_prompt,
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
    except Exception as exc:
        elapsed = time.monotonic() - start
        logger.error("Gemini API error after %.1fs: %s", elapsed, exc)
        raise GeminiError(f"API call failed: {exc}") from exc

    elapsed = time.monotonic() - start

    # Log performance metrics
    input_tokens = getattr(response, "usage_metadata", None)
    if input_tokens:
        logger.info(
            "Gemini call: %.1fs, input_tokens=%s, output_tokens=%s",
            elapsed,
            getattr(input_tokens, "prompt_token_count", "?"),
            getattr(input_tokens, "candidates_token_count", "?"),
        )
    else:
        logger.info("Gemini call: %.1fs (token counts unavailable)", elapsed)

    # Parse JSON from response
    raw_text = response.text
    if not raw_text:
        raise GeminiError("Empty response from Gemini")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        logger.error("JSON parse failed: %s\nRaw: %s", exc, raw_text[:500])
        raise GeminiError(f"Invalid JSON in response: {exc}") from exc

    # Cache on success (first attempt only)
    if retry_prompt is None:
        _cache[key] = parsed

    return parsed


class GeminiError(Exception):
    """Any error from the Gemini API layer."""
    pass


def clear_cache():
    """Clear the response cache (for testing)."""
    _cache.clear()


def get_stats() -> dict[str, Any]:
    """Return cache stats for the dashboard."""
    return {
        "cache_size": len(_cache),
        "model": _model_name,
    }
