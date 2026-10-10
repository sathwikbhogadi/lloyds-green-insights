"""Presentation vocabulary. No backend dependencies except optional code descriptions."""
import re

try:
    from contracts.reason_codes import describe as _describe
except ImportError:
    _describe = None

PRODUCTS = {
    "GP01": "EV Finance", "GP02": "Green Home Loan",
    "GP03": "Solar Finance", "GP04": "Paperless Banking",
}
OPPORTUNITIES = {
    "EV_FINANCE": "EV Finance", "GREEN_HOME": "Green Home Loan",
    "SOLAR_FINANCE": "Solar Finance", "PAPERLESS": "Paperless Banking",
}
REASONS = {
    "HIGH_FUEL_SPEND": "Your fuel spending is higher than most customers'.",
    "HIGH_ANNUAL_MILEAGE": "You drive more miles than most customers each year.",
    "EXISTING_VEHICLE": "You currently drive a petrol, diesel or hybrid vehicle.",
    "EXISTING_VEHICLE_LOAN": "You already finance a vehicle with us.",
    "OLDER_VEHICLE": "Your vehicle is 8 or more years old.",
    "HOME_OWNER": "You own your home.",
    "EXISTING_MORTGAGE": "You have a mortgage with us.",
    "HIGH_ELECTRICITY_USE": "Your electricity use is higher than most homes'.",
    "HIGH_GAS_USE": "Your gas use is higher than most homes'.",
    "HIGH_ENERGY_SPEND": "Your energy bills are higher than most customers'.",
    "HOME_IMPROVEMENT_ACTIVITY": "You have been spending on home improvements.",
    "GOOD_SOLAR_REGION": "Your region gets above-average sunlight for solar panels.",
    "PAPER_STATEMENTS": "You still receive paper statements.",
    "HIGH_DIGITAL_ACTIVITY": "You use online and mobile banking a lot.",
    "LOW_BRANCH_USE": "You rarely visit a branch.",
    "SUSTAINABILITY_PREFERENCE": "You told us sustainability matters to you.",
    "ALREADY_EV_OWNER": "You already drive an electric vehicle.",
    "NOT_HOME_OWNER": "This product is for homeowners.",
    "EXISTING_SOLAR": "You already have solar panels.",
    "ALREADY_PAPERLESS": "You already receive digital statements only.",
    "ALREADY_HOLDS_PRODUCT": "You already have this product with us.",
    "MISSING_ENERGY_DATA": "We don't have your home energy usage data.",
    "MISSING_MILEAGE": "We don't know your annual mileage.",
    "MISSING_SUSTAINABILITY_PREFERENCE": "You haven't told us your sustainability preference.",
    "THIN_TRANSACTION_HISTORY": "We only have a few months of your transactions.",
    "CONFLICT_EV_WITH_FUEL_SPEND": "Our records show an electric vehicle, but you also spend on petrol or diesel.",
    "MISSING_DEMOGRAPHICS": "Some of your basic profile details are missing.",
}
FIELDS = {
    "spend_fuel_12m": "Fuel", "spend_electricity_12m": "Electricity",
    "spend_gas_12m": "Gas", "spend_public_transport_12m": "Public transport",
    "spend_home_improvement_12m": "Home improvement",
    "spend_automotive_12m": "Car costs (servicing, insurance, parking...)",
    "spend_utilities_12m": "Utilities", "fuel_txn_count_12m": "Fuel purchases per year",
    "elec_kwh_12m": "Electricity use (kWh/year)", "gas_kwh_12m": "Gas use (kWh/year)",
    "energy_months_observed": "Months of energy data",
    "paper_statements_last_month": "Paper statements last month",
    "paper_statements_12m": "Paper statements per year",
    "digital_txn_mean": "Online/mobile transactions per month",
    "branch_visits_mean": "Branch visits per month",
    "tenure_months": "Customer for (months)", "months_observed": "Months of transaction history",
    "home_owner": "Owns home", "has_solar_pv": "Has solar panels",
    "annual_mileage": "Annual mileage", "vehicle_age": "Vehicle age (years)",
    "has_vehicle": "Has a vehicle", "vehicle_type": "Vehicle type", "fuel_type": "Fuel type",
    "sustainability_preference": "Sustainability preference", "digital_usage": "Digital banking use",
    "age": "Age", "income_band": "Annual income band", "postcode": "Postcode area",
    "has_mortgage": "Has a mortgage", "has_vehicle_loan": "Has vehicle finance",
    "has_investments": "Has investments", "n_products": "Number of products held",
    "holds_gp01": "Holds EV Finance", "holds_gp02": "Holds Green Home Loan",
    "holds_gp03": "Holds Solar Finance", "digital_usage_ord": "Digital usage category",
}
FLAGS = {
    "flag_missing_energy": "MISSING_ENERGY_DATA", "flag_missing_mileage": "MISSING_MILEAGE",
    "flag_missing_pref": "MISSING_SUSTAINABILITY_PREFERENCE",
    "flag_thin_history": "THIN_TRANSACTION_HISTORY",
    "flag_missing_demographics": "MISSING_DEMOGRAPHICS",
    "flag_conflict_ev_fuel": "CONFLICT_EV_WITH_FUEL_SPEND",
}
DATES = {
    "last_transaction_date": "Last transaction", "last_energy_month": "Last energy month",
    "last_digital_month": "Last digital month", "vehicles_as_of": "Vehicle records as of",
    "transactions": "Transactions", "energy_usage": "Energy usage",
    "digital_usage": "Digital usage", "products": "Product records",
    "customers": "Customer records", "vehicles": "Vehicle records",
}
SOURCES = {
    "transactions": "Transactions", "energy_usage": "Energy usage",
    "digital_usage": "Digital usage", "customers": "Customer records",
    "products": "Product records", "vehicles": "Vehicle records",
}
STATUSES = {
    "RECOMMENDED": "Recommended", "INSUFFICIENT_DATA": "Insufficient data",
    "NOT_RECOMMENDED": "Not recommended", "RULED_OUT": "Not suggested",
    "REVIEW": "Needs human review", "UNKNOWN": "Status not available",
}
METRICS = {
    "emissions_kg_co2e": "Emissions", "energy_kwh": "Energy",
    "paper_sheets": "Paper", "digital_adoption": "Digital adoption",
}
DISCLAIMER = (
    "Hackathon prototype built on synthetic data. Not a Lloyds Banking Group product or system. "
    "All impact figures are modelled estimates."
)


def code_text(code):
    # The brief's exact wording takes precedence over differing backend versions.
    if code in REASONS:
        return REASONS[code]
    if _describe and isinstance(code, str):
        try:
            description = _describe(code)
            if isinstance(description, str) and description and description != code:
                return readable(description)
        except (KeyError, ValueError, TypeError):
            pass
    return "A reason was returned without a recognised plain-English description."


def readable(value):
    """Translate known tokens even inside API formula/reason strings; never render raw keys."""
    if value is None:
        return "Not available"
    text = str(value)
    vocabulary = {**FIELDS, **DATES, **PRODUCTS, **OPPORTUNITIES, **REASONS}
    text = re.sub(r"\b[A-Za-z][A-Za-z0-9_]*\b", lambda m: vocabulary.get(m[0], m[0]), text)
    # Unknown identifiers are only reformatted as words, never assigned a meaning.
    return re.sub(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b",
                  lambda m: m[0].replace("_", " ").lower(), text)


def field_label(field):
    return FIELDS.get(field, readable(field).capitalize())
