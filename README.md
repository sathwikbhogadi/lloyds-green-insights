# Green Customer Insights Platform (Megathon X - Lloyds PS1)

## Quick start
```bash
pip install -r requirements.txt
python data/generate_synthetic.py           # 20,000 customers, ~1.5 min, ~2 GB RAM, ~360 MB on disk
python data/generate_synthetic.py --n 2000  # fast run for development
python -m contracts.schema               # checks the output contract
```
Same seed (42) = byte-identical data on every machine.

## Data at a glance
| File | What it is |
|------|------------|
| customers.csv | age, income band, postcode district, home owner, digital usage band, sustainability preference (40% unanswered) |
| transactions.csv | ~4.4M raw bank-statement lines, 12 months up to the 2026-03-31 cutoff |
| products.csv | products held before the cutoff (incl. existing green products) |
| vehicles.csv | recorded vehicles; ~6% missing mileage |
| energy_usage.csv | monthly kWh; ~8% of customers have no energy data |
| digital_usage.csv | monthly statements (digital vs paper), app transactions, branch visits |
| labels_transaction_category.csv | ground-truth category per transaction (FR2 labels) |
| labels_takeup.csv | take-up in the 6 months after cutoff, per customer x GP01-GP04, with `applicable` and the rule-out reason |
| splits.csv | customer-level train / val / test (70/15/15) |
| scenario_catalog.csv | customers matching each judge scenario (missing data, conflicts, ruled-out products, thin files) |
| _private/ | hidden traits and true propensities - **audit only, never a feature** |

## Rules everyone follows
1. Features use only data on or before `config.CUTOFF_DATE`.
2. Split by `splits.csv`. Never re-split.
3. Fit scalers/encoders/thresholds on **train** only.
4. Never read `data/generated/_private/` outside the label-audit notebook.
5. Every output goes through `contracts/schema.py`. Codes come only from `contracts/reason_codes.py`.
6. Category boundaries: `data/reference/category_boundaries.md`.
7. Emissions factors and assumptions: `data/reference/*.csv`. Rows with `verified=FALSE` must be checked against the official source before submission.
