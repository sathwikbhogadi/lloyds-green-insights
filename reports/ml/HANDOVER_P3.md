# ML handover to P3 (rules gate + recommender)

## Build everything (from the repo root, about 3 minutes on 20,000 customers)

```bash
python data/generate_synthetic.py            # data/generated/
python -m models.txn_classifier              # artifacts/txn_categories_pred.csv
python -m pipeline.features                  # artifacts/features.csv (P1; predicted categories)
python -m pipeline.customer360               # artifacts/customer360.csv (FR1 view for the dashboard)
python -m models.propensity --product all    # main models + calibrators
python -m models.confidence --product all    # bootstrap models
python -m models.reason_codes_ml             # train percentiles for reason codes
python -m models.predict --all               # artifacts/propensity_scores.csv (v1)
python -m models.thresholds                  # artifacts/thresholds.json
```

Run them in this order. `models.propensity` also writes a v0 placeholder scores file; `models.predict --all`
overwrites it with the real v1 file.

Features come from P1's `pipeline.features`. The earlier P2 stand-in (`models/features_standin.py`) is kept only
as a cross-check: on the full data both produce a byte-identical `features.csv`, so every ML result is the same.

## `artifacts/propensity_scores.csv`
One row per customer x product (GP01-GP04), **all** customers and splits (80,000 rows).

| column | meaning |
|---|---|
| customer_id, product_id, split | identifiers |
| propensity | calibrated probability of take-up in 2026-04-01..2026-09-30 |
| propensity_uncalibrated | raw model output (audit only) |
| confidence, agreement, completeness | confidence in [0, 1] and its parts (`confidence.md`) |
| reason_codes | **JSON list**, e.g. `["HIGH_FUEL_SPEND", "EXISTING_VEHICLE"]`; `[]` when none |
| data_quality_codes | **JSON list**; `[]` when none |
| evidence_json | **JSON list** of `contracts.schema.Evidence` dicts (reason codes first, then data-quality codes) |
| model_version | `gp01-lgbm-v1` ... `gp04-lgbm-v1` |

A plain `pd.read_csv` gives no NaN in the three list columns. Parse them with `json.loads`.

## What ML does NOT do (your side)
- **Eligibility / rule-outs:** every customer is scored, including ones the data rules out (EV owners, renters,
  existing solar, already paperless, already holds product). The rules gate must set RULED_OUT first.
  `has_solar_pv` and `holds_gp01..03` are in `artifacts/features.csv` for this.
- **HOME_OWNER** is never emitted by ML (home ownership is not a model input; GP02/GP03 are only for
  homeowners). Show it as an eligibility fact from the rules gate if you want it.
- **No reason codes:** a customer can have `[]` (among the top 20% of eligible customers: 0-2% for GP01-GP03, 12% for GP04; see `reason_codes.md`). Show "no
  specific reason"; never invent one.
- **CONFLICT_EV_WITH_FUEL_SPEND** in `data_quality_codes` should set `needs_human_review = True`.

## Thresholds: `artifacts/thresholds.json`
RECOMMENDED if eligible and `propensity >= products[GPxx].threshold`, else NOT_RECOMMENDED. Method (in the file):
max F1 on validation customers for whom the product is applicable, capped at the top 20%.

| product | threshold | val share recommended | val precision | val recall |
|---|---|---|---|---|
| GP01 | 0.137 | 13.2% | 23.0% | 44.4% |
| GP02 | 0.147 | 11.4% | 23.2% | 43.5% |
| GP03 | 0.171 | 6.5% | 51.3% | 61.1% |
| GP04 | 0.415 | 19.8% | 63.6% | 54.4% |

## CONFIDENCE_MIN (INSUFFICIENT_DATA)
Your choice; see `confidence_distribution.md`. Median confidence is ~0.91-0.94 and at most ~2% of customers are
below 0.6. Note from `confidence.md`: confidence is a heuristic and tends to be somewhat lower for
higher-propensity customers.

## Test-set predictions (deliverable I): one step, after the hour-18 freeze

```bash
python -m models.predict --test-predictions
```

- Writes `predictions/test_predictions.csv`: the 3,000 test-split customers x 4 products = 12,000 rows, with the
  same columns as `propensity_scores.csv` (split = `test`, model_version `gpXX-lgbm-v1`).
- Uses the already-trained models in `artifacts/`; it does not retrain and does not read test labels. Takes a
  few seconds.
- Run it **once**, after the freeze and after the final rebuild above. It refuses to overwrite an existing file;
  `--force` only if the team agrees to regenerate.
- Dry-run checked: the output equals the test rows of `propensity_scores.csv` exactly.
- It contains scores only. If the submission also needs the final status (RECOMMENDED / RULED_OUT / ...), run the
  rules gate / recommender over this file.

## API
```python
from models.predict import Scorer
scorer = Scorer()                         # load once at start-up (~0.1 s)
scorer.score_customer("C10001")           # 4 dicts with parsed lists; ~0.2 s per customer
```
