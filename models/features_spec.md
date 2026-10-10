# Features contract: `artifacts/features.csv` (agreed P1 ↔ P2)

Single source of truth for the per-customer feature table. `pipeline/features.py` (P1) and
`models/features_standin.py` (P2 stand-in) must both produce exactly this. Switching from the stand-in to
P1's file must be a one-line change.

One row per customer (every customer in `customers.csv`, all splits). Written by
`python -m pipeline.features --data DIR` (default `config.GENERATED_DIR`) to `artifacts/features.csv`.
Do NOT encode, scale, impute or split here; model code does that on train only.
Keep NaN as NaN (empty in the CSV) wherever stated.

## Global rules
- Only rows dated <= `config.CUTOFF_DATE` (2026-03-31) from transactions, energy_usage, digital_usage, and
  products (`start_date`). Assert it.
- Products: only `status == "active"` AND `start_date <= cutoff`.
- Never read `data/generated/_private/`, `labels_takeup.csv` or `scenario_catalog.csv`.
- Transaction categories come from `artifacts/txn_categories_pred.csv` (column `predicted_category`), produced
  by `python -m models.txn_classifier --data DIR`. Join on `transaction_id`.

## Columns (exact names, in this order)

| column | type | definition |
|---|---|---|
| customer_id | str | from customers.csv |
| age | float | `customers.age`; NaN if missing |
| income_band_ord | float | `<20k`=0, `20-35k`=1, `35-50k`=2, `50-75k`=3, `75-100k`=4, `100k+`=5; NaN if missing |
| home_owner | int 0/1 | `customers.home_owner` (boolean True/False in the CSV) |
| region | str | postcode area = leading letters of `postcode` (regex `^[A-Z]+`, e.g. `M14`→`M`, `SW1`→`SW`), joined to `postcode_regions.csv` |
| tenure_months | int | whole calendar months from `customer_since` to 2026-03-31: `(2026 − year)·12 + (3 − month)` |
| months_observed | int 1–12 | calendar months from max(`customer_since`, 2025-04-01) to 2026-03-31 inclusive, clipped to [1, 12] |
| sustainability_pref_ord | float | `low`=0, `medium`=1, `high`=2; NaN if blank |
| digital_usage_ord | int | `low`=0, `medium`=1, `high`=2 |
| spend_fuel_12m | float | annualised net spend in category Fuel (see "Spend") |
| spend_electricity_12m | float | same, Electricity |
| spend_gas_12m | float | same, Gas |
| spend_public_transport_12m | float | same, Public Transport |
| spend_home_improvement_12m | float | same, Home Improvement |
| spend_automotive_12m | float | same, Automotive |
| spend_utilities_12m | float | same, Utilities |
| fuel_txn_count_12m | float | number of Fuel debit transactions ÷ months_observed × 12 |
| has_vehicle | int 0/1 | 1 if the customer has a row in `vehicles.csv` |
| fuel_type | str | `vehicles.fuel_type` (`petrol/diesel/hybrid/electric`); **`"none"` when no row in vehicles.csv** |
| vehicle_age | float | `vehicles.vehicle_age`; NaN when no vehicle |
| annual_mileage | float | `vehicles.annual_mileage`; NaN when no vehicle OR mileage blank |
| has_vehicle_loan | int 0/1 | active `VEHICLE_LOAN` |
| has_mortgage | int 0/1 | active `MORTGAGE` |
| has_investments | int 0/1 | active `INVESTMENTS` |
| n_products | int | count of active products (all types, incl. CURRENT_ACCOUNT and GP products) |
| holds_gp01 | int 0/1 | active product whose name **starts with** `GP01` (`GP01_EV_FINANCE`) |
| holds_gp02 | int 0/1 | starts with `GP02` (`GP02_GREEN_HOME_LOAN`) |
| holds_gp03 | int 0/1 | starts with `GP03` (`GP03_SOLAR_FINANCE`). The loan product, NOT "has solar panels" |
| elec_kwh_12m | float | sum(electricity_kwh) ÷ energy_months_observed × 12; **NaN if energy_months_observed == 0** |
| gas_kwh_12m | float | same with gas_kwh (0 is valid for electric-heated homes); NaN if no energy data |
| energy_months_observed | int 0–12 | number of months with an energy_usage row (missing months are absent rows); 0 if none |
| paper_statements_last_month | float | `paper_statements` in the customer's most recent digital_usage month; NaN if no rows |
| paper_statements_12m | float | sum(paper_statements) ÷ months with digital rows × 12; NaN if no rows |
| digital_txn_mean | float | mean `digital_transactions` per observed month; NaN if no rows |
| branch_visits_mean | float | mean `branch_visits` per observed month; NaN if no rows |
| flag_missing_energy | int 0/1 | energy_months_observed == 0 (a few missing months are NOT flagged; they are annualised) |
| flag_missing_mileage | int 0/1 | has_vehicle == 1 AND annual_mileage is NaN. **No vehicle → 0** |
| flag_missing_pref | int 0/1 | sustainability_preference blank |
| flag_thin_history | int 0/1 | months_observed <= 3 |
| flag_missing_demographics | int 0/1 | age NaN OR income_band NaN |
| flag_conflict_ev_fuel | int 0/1 | fuel_type == "electric" AND spend_fuel_12m >= 50 |
| has_solar_pv | int 0/1 | `customers.has_solar_pv` (updated generator). Pass-through only: a rule-out for P3, never a GP03 model input |

## Spend (all `spend_*` columns)
1. Join transactions to the category file on `transaction_id`.
2. Per customer and category: net = sum(amount where `debit_credit == "D"`) − sum(amount where
   `debit_credit == "C"`), **ignoring credits in category Other** (salary and transfers must not reduce spend).
   Refunds therefore reduce their merchant's category (e.g. a petrol-station refund reduces fuel spend).
   `amount` is always positive; direction comes from `debit_credit`.
3. Annualise: net ÷ months_observed × 12, then clip at 0.
4. No transactions in a category → 0 (not NaN).

## Self-checks the script must print and assert
- rows == number of customers, `customer_id` unique, columns == this list, in this order
- no date > 2026-03-31 used
- ICE owners (petrol/diesel/hybrid): ≥ 95% have spend_fuel_12m > 0
- EV owners: most have spend_fuel_12m < 50 (the rest are the conflict scenario, ~18%)
- flag_missing_energy == 1 ⇒ elec_kwh_12m is NaN (never 0)
- holds_gp01/02/03 sums > 0
- % missing per column
