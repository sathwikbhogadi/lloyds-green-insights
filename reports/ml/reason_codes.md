# Reason codes - coverage

Reason codes come from LightGBM per-customer contributions (`pred_contrib`). A code is shown only if it is on the product's allowed list, its features push this customer's propensity **up**, and its fixed condition holds (75th / 25th percentiles of train customers; not changed after seeing results). Top 3 by contribution.

`HOME_OWNER` is never produced by the ML: home ownership is not a model input (GP02/GP03 are only scored for homeowners), so it is an eligibility fact shown via the rules gate.

Share of customers with at least one reason code, among the top 20% by propensity (all customers, all splits):

| product | allowed codes | top-20% customers | with >= 1 code | most common codes |
|---|---|---|---|---|
| GP01 | 6 | 4,000 | 99.8% | EXISTING_VEHICLE (71%), HIGH_FUEL_SPEND (66%), HIGH_ANNUAL_MILEAGE (50%) |
| GP02 | 6 | 4,000 | 99.8% | HOME_IMPROVEMENT_ACTIVITY (75%), HIGH_GAS_USE (61%), HIGH_ENERGY_SPEND (39%) |
| GP03 | 5 | 4,000 | 96.0% | HIGH_ENERGY_SPEND (64%), HIGH_ELECTRICITY_USE (63%), GOOD_SOLAR_REGION (51%) |
| GP04 | 4 | 4,000 | 100.0% | HIGH_DIGITAL_ACTIVITY (100%), LOW_BRANCH_USE (87%), SUSTAINABILITY_PREFERENCE (24%) |

Customers with no code are shown with no specific reason; the system never invents one.
