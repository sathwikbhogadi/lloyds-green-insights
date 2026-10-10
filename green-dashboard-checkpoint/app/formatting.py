"""Display formatting only: no scoring, aggregation or impact calculations."""
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
import math

from app.labels import readable

NA = "Not available"


def is_number(value):
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool) and math.isfinite(value)


def number(value, places=0, impact=False):
    if not is_number(value):
        return NA
    if impact and abs(value) >= 100:
        rounded = Decimal(str(value)).quantize(Decimal("1E1"), rounding=ROUND_HALF_UP)
        return f"{rounded:,.0f}"
    return f"{value:,.{places}f}"


def gbp(value):
    return f"£{number(value, 2)}" if is_number(value) else NA


def percent(value):
    return f"{value:.1%}" if is_number(value) else NA


def yes_no(value):
    return "Yes" if value == 1 else "No" if value == 0 else NA


def uk_date(value):
    if not value:
        return NA
    try:
        parsed = date.fromisoformat(str(value)[:10])
        return f"{parsed.day} {parsed:%b %Y}"
    except (ValueError, TypeError):
        return NA


def uk_timestamp(value):
    if not value:
        return NA
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        zone = f" {parsed:%z}" if parsed.tzinfo else " (time zone not supplied)"
        return f"{uk_date(value)} at {parsed:%H:%M:%S}{zone}"
    except (ValueError, TypeError):
        return NA


def outcome_window(value):
    if not value:
        return NA
    parts = str(value).split(" to ")
    return " to ".join(uk_date(part) for part in parts) if len(parts) == 2 else readable(value)


def with_unit(value, unit):
    if value is None:
        return NA
    if unit == "GBP/year":
        return f"{gbp(value)} per year"
    if unit == "GBP":
        return gbp(value)
    display = f"{value:,}" if is_number(value) else readable(value)
    return f"{display} {readable(unit)}" if unit else display


def impact_value(item):
    """Every numerical impact display carries estimate, unit and annual period."""
    unit = item.get("unit")
    if item.get("value") is None:
        if item.get("status") == "INSUFFICIENT_DATA":
            return "Not available — cannot be estimated: missing data"
        if item.get("status") == "NOT_APPLICABLE":
            return "Not available — not applicable"
        return NA
    if not unit:
        return "Not available — impact unit was not supplied by the API"
    if item.get("horizon") not in (None, "per year"):
        return "Not available — the API did not return an annual impact"
    value = item["value"]
    display = number(value, 1, impact=True) if item.get("metric") in {
        "emissions_kg_co2e", "energy_kwh"
    } else number(value, 1)
    return f"{display} {readable(unit)} per year (estimate)"
