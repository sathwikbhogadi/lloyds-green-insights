"""
Single registry of every code the system is allowed to emit.

Rules:
- Models and rules may ONLY emit codes listed here.
- The LLM receives the `customer_text` for each code, so it never has to
  invent what a code means.
- Adding a code = add it here + tell the team.
"""

# Why a product WAS suggested (FR3 / FR7).
REASON_CODES = {
    # EV finance (GP01)
    "HIGH_FUEL_SPEND":        "Your fuel spending is higher than most customers'.",
    "HIGH_ANNUAL_MILEAGE":    "You drive more miles than most customers each year.",
    "EXISTING_VEHICLE":       "You currently drive a petrol, diesel or hybrid vehicle.",
    "EXISTING_VEHICLE_LOAN":  "You already finance a vehicle with us.",
    "OLDER_VEHICLE":          "Your vehicle is 8 or more years old.",
    # Home / solar (GP02, GP03)
    "HOME_OWNER":             "You own your home.",
    "EXISTING_MORTGAGE":      "You have a mortgage with us.",
    "HIGH_ELECTRICITY_USE":   "Your electricity use is higher than most homes'.",
    "HIGH_GAS_USE":           "Your gas use is higher than most homes'.",
    "HIGH_ENERGY_SPEND":      "Your energy bills are higher than most customers'.",
    "HOME_IMPROVEMENT_ACTIVITY": "You have been spending on home improvements.",
    "GOOD_SOLAR_REGION":      "Your region gets above-average sunlight for solar panels.",
    # Paperless (GP04)
    "PAPER_STATEMENTS":       "You still receive paper statements.",
    "HIGH_DIGITAL_ACTIVITY":  "You use online and mobile banking a lot.",
    "LOW_BRANCH_USE":         "You rarely visit a branch.",
    # Green investments / green loans (GP05, GP06 - optional products)
    "EXISTING_INVESTMENTS":   "You already hold investments with us.",
    "HIGH_SAVINGS_BALANCE":   "Your savings and investment balances are higher than most customers'.",
    "EXISTING_BORROWING":     "You already borrow with us (a personal loan or credit card).",
    "GREEN_USE_CASE":         "You have been spending on home improvements or shared bikes, which a green loan can fund.",
    # Shared
    "SUSTAINABILITY_PREFERENCE": "You told us sustainability matters to you.",
}

# Why a product was NOT suggested because the data rules it out (FR7).
RULE_OUT_CODES = {
    "ALREADY_EV_OWNER":       "You already drive an electric vehicle.",
    "NOT_HOME_OWNER":         "This product is for homeowners.",
    "EXISTING_SOLAR":         "You already have solar panels.",
    "ALREADY_PAPERLESS":      "You already receive digital statements only.",
    "ALREADY_HOLDS_PRODUCT":  "You already have this product with us.",
    "NO_ELIGIBLE_USE_CASE":   "We could not see a green purpose this loan could fund.",
}

# Problems with the data itself. These lower confidence and are shown to the
# user and the LLM so they are never hidden (Section 9 scenario tests).
DATA_QUALITY_CODES = {
    "MISSING_ENERGY_DATA":       "We don't have your home energy usage data.",
    "MISSING_MILEAGE":           "We don't know your annual mileage.",
    "MISSING_SUSTAINABILITY_PREFERENCE": "You haven't told us your sustainability preference.",
    "THIN_TRANSACTION_HISTORY":  "We only have a few months of your transactions.",
    "CONFLICT_EV_WITH_FUEL_SPEND": "Our records show an electric vehicle, but you also spend on petrol or diesel.",
    "MISSING_DEMOGRAPHICS":      "Some of your basic profile details are missing.",
}

ALL_CODES = {**REASON_CODES, **RULE_OUT_CODES, **DATA_QUALITY_CODES}


def describe(code: str) -> str:
    """Plain-language meaning of a code. Raises if the code is unknown."""
    if code not in ALL_CODES:
        raise KeyError(f"Unknown code '{code}'. Add it to contracts/reason_codes.py first.")
    return ALL_CODES[code]
