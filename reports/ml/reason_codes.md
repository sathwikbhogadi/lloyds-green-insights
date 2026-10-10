# Reason codes - coverage

Reason codes come from LightGBM per-customer contributions (`pred_contrib`). A code is shown only if it is on the product's allowed list, its features push this customer's propensity **up**, and its fixed condition holds (75th / 25th percentiles of train customers; not changed after seeing results). Top 3 by contribution.

Allowed codes: **GP01** HIGH_FUEL_SPEND, HIGH_ANNUAL_MILEAGE, EXISTING_VEHICLE, EXISTING_VEHICLE_LOAN, OLDER_VEHICLE, SUSTAINABILITY_PREFERENCE; **GP02** EXISTING_MORTGAGE, HIGH_ELECTRICITY_USE, HIGH_GAS_USE, HIGH_ENERGY_SPEND, HOME_IMPROVEMENT_ACTIVITY, SUSTAINABILITY_PREFERENCE; **GP03** EXISTING_MORTGAGE, HIGH_ELECTRICITY_USE, HIGH_ENERGY_SPEND, GOOD_SOLAR_REGION, SUSTAINABILITY_PREFERENCE; **GP04** PAPER_STATEMENTS, HIGH_DIGITAL_ACTIVITY, LOW_BRANCH_USE, SUSTAINABILITY_PREFERENCE.

`HOME_OWNER` is never produced by the ML: home ownership is not a model input (GP02/GP03 are only scored for homeowners), so it is an eligibility fact shown via the rules gate.

## Coverage among eligible customers (main result)

Eligible = not ruled out by the data (same rule-outs as the rules gate: EV owner without fuel spend; not a homeowner for GP02/GP03; existing solar for GP03; already paperless for GP04; already holds the product). Share with at least one reason code among the top 20% of eligible customers by propensity (all splits):

| product | allowed codes | customers | top-20% customers | with >= 1 code | most common codes |
|---|---|---|---|---|---|
| GP01 | 6 | 19,257 | 3,853 | 99.9% | EXISTING_VEHICLE (71%), HIGH_FUEL_SPEND (67%), HIGH_ANNUAL_MILEAGE (50%) |
| GP02 | 6 | 11,808 | 2,362 | 100.0% | HOME_IMPROVEMENT_ACTIVITY (82%), HIGH_GAS_USE (68%), HIGH_ENERGY_SPEND (42%) |
| GP03 | 5 | 11,413 | 2,283 | 97.2% | HIGH_ENERGY_SPEND (78%), HIGH_ELECTRICITY_USE (70%), GOOD_SOLAR_REGION (45%) |
| GP04 | 4 | 8,066 | 1,614 | 88.1% | PAPER_STATEMENTS (55%), LOW_BRANCH_USE (55%), HIGH_DIGITAL_ACTIVITY (32%) |

Customers with no code are shown with no specific reason; the system never invents one.

---

<sub>Footnote - same table over **all** customers, including those the rules gate rules out (e.g. already-paperless customers dominate GP04's top 20%, so PAPER_STATEMENTS rarely appears there):</sub>

| product | allowed codes | customers | top-20% customers | with >= 1 code | most common codes |
|---|---|---|---|---|---|
| GP01 | 6 | 20,000 | 4,000 | 99.8% | EXISTING_VEHICLE (71%), HIGH_FUEL_SPEND (66%), HIGH_ANNUAL_MILEAGE (50%) |
| GP02 | 6 | 20,000 | 4,000 | 99.8% | HOME_IMPROVEMENT_ACTIVITY (75%), HIGH_GAS_USE (61%), HIGH_ENERGY_SPEND (39%) |
| GP03 | 5 | 20,000 | 4,000 | 95.2% | HIGH_ENERGY_SPEND (64%), HIGH_ELECTRICITY_USE (63%), GOOD_SOLAR_REGION (47%) |
| GP04 | 4 | 20,000 | 4,000 | 100.0% | HIGH_DIGITAL_ACTIVITY (100%), LOW_BRANCH_USE (87%), SUSTAINABILITY_PREFERENCE (24%) |
