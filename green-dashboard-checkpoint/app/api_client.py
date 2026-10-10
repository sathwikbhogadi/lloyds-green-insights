"""HTTP-only backend access. Cache successful responses, never transport failures."""
import os
from urllib.parse import quote

import requests
import streamlit as st


class APIError(Exception):
    """A safe, user-facing error; no credentials or tracebacks in the interface."""


def base_url():
    return os.environ.get("GREEN_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")


def _request(base, path, params, read_timeout):
    try:
        response = requests.get(base + path, params=dict(params), timeout=(5, read_timeout))
    except requests.Timeout as exc:
        raise APIError("The API took too long to respond. Try again, or turn off AI wording.") from exc
    except requests.RequestException as exc:
        raise APIError(
            "Cannot reach the API. From the repository root, start it with "
            "`uvicorn api.main:app --port 8000`. If it runs on another laptop, check GREEN_API_URL."
        ) from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise APIError("The API returned an unreadable response. Check the backend terminal.") from exc
    if response.status_code == 404:
        raise APIError("Customer not found. Check the customer ID or choose one from the list.")
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if response.status_code == 503:
            raise APIError("Backend not ready. " + (detail if isinstance(detail, str) else "Check the backend terminal for rebuild instructions."))
        if response.status_code == 422:
            raise APIError("The API could not accept this selection. " + (detail if isinstance(detail, str) else "Check the customer ID and filters."))
        raise APIError("The API could not complete the request. Check the backend terminal.")
    if not isinstance(payload, dict):
        raise APIError("The API returned an unexpected response format. Check the backend contract.")
    return payload


@st.cache_data(ttl=300, max_entries=256, show_spinner=False)
def _get(base, path, params=(), read_timeout=30):
    return _request(base, path, params, read_timeout)


@st.cache_data(ttl=15, max_entries=8, show_spinner=False)
def _health(base):
    return _request(base, "/health", (), 30)


def health():
    return _health(base_url())


def customers(split=None):
    params = {"limit": 50, "offset": 0}
    if split:
        params["split"] = split
    return _get(base_url(), "/customers", tuple(sorted(params.items())))


def profile(customer_id):
    return _get(base_url(), f"/customers/{quote(customer_id.strip().upper(), safe='')}/profile")


def insights(customer_id, use_llm=False):
    return _get(
        base_url(), f"/customers/{quote(customer_id.strip().upper(), safe='')}/insights",
        (("use_llm", "true" if use_llm else "false"),), 90,
    )


def clear_cache():
    _get.clear()
    _health.clear()
