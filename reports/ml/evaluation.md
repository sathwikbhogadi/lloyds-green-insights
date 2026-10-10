# ML evaluation report (deliverable G)

Green Customer Insights Platform, Lloyds PS1. All numbers are on the **validation** split of the
20,000-customer synthetic dataset (seed 42). The test split is used once, at the end, only for
`predictions/test_predictions.csv`. Detailed reports are linked in each section; this page is the summary.

## 1. Data, splits and leakage control

- **Data:** synthetic only (`data/generate_synthetic.py`). 20,000 customers, 4.39M transactions, 12 months of
  history (2025-04-01 to 2026-03-31 = cutoff). Take-up is measured in a fixed 6-month outcome window
  (2026-04-01 to 2026-09-30).
- **Splits:** customer-level, fixed in `splits.csv`: train 14,000 / val 3,000 / test 3,000. Never re-split.
- **Take-up base rates** (customers for whom the product is applicable):

| product | train | val | test |
|---|---|---|---|
| GP01 EV finance | 910 / 13,480 (6.8%) | 198 / 2,886 (6.9%) | 208 / 2,891 (7.2%) |
| GP02 Green home | 495 / 8,265 (6.0%) | 108 / 1,781 (6.1%) | 100 / 1,762 (5.7%) |
| GP03 Solar | 411 / 7,963 (5.2%) | 95 / 1,740 (5.5%) | 75 / 1,710 (4.4%) |
| GP04 Paperless | 1,251 / 5,703 (21.9%) | 270 / 1,165 (23.2%) | 264 / 1,198 (22.0%) |

- **How leakage is prevented:**
  - Features use only data on or before the cutoff (asserted). Rows dated later are ignored, and a test injects
    such rows to check this.
  - Labels live in separate files. `take_up_date`, `not_applicable_reason`, product holdings and `has_solar_pv`
    are never model inputs. A test checks the forbidden list.
  - Hidden ground truth (`_private/`) is never read by model code. A test scans `models/` for it.
  - Encoders, percentiles, models and calibrators are fitted on train only. Stored row counts are tested.
    Recommendation thresholds are set on val. Test is not used.
  - Same seed gives an identical scores file (tested). A full rebuild reproduced `propensity_scores.csv`
    byte for byte.

## 2. Transaction categoriser (FR2)
Details: [txn_classifier.md](txn_classifier.md)

| test | keyword rules (baseline) | TF-IDF char n-grams + logistic regression |
|---|---|---|
| Val transactions (4.39M rows -> 3,208 unique strings), macro-F1 | 1.000 | 1.000 |
| 20 tricky boundary pairs (BP vs BP PULSE, DART CHARGE, BRITISH GAS x3, ...) | 20/20 | 20/20 |
| 32 hand-written merchants not in the generator, accuracy | 0.56 | 0.53 |
| Leave-merchant-out (16 brands removed from training), accuracy | not a fair test* | 0.50 |

\*The keyword rules were written by someone who already knew those brand names.

- **Honest reading:** the generator draws merchants from a closed list shared by train and val, so 100% in
  distribution is guaranteed and says little. On unseen merchants, the model works when the text carries meaning
  (PETROL, WATER, GAS SUPPLY, INSULATION, MOTOR, RAIL) and fails on bare brand names (ESSO, SCREWFIX, KWIK FIT).
- **Hybrid (keyword fallback for low-confidence predictions): considered but not built.** On our data every
  downstream feature and score is identical with the plain model, so we prioritised integration. It would mainly
  help with brand-new merchants (unseen-merchant accuracy about 0.5 for both the model and the keyword rules),
  which we report as a limitation.
- **Downstream check:** features built from predicted categories are byte-identical to features built from true
  labels, so every propensity result below is unaffected by categoriser errors on this data.

## 3. Propensity models (FR3)
Details: [propensity.md](propensity.md) (tables, reliability plots, feature importance)

Population: customers for whom the product is applicable. Models are trained on train; LightGBM's tree count
is chosen by 5-fold CV on train (never by early stopping on val).

| product | rule score | logistic regression | **LightGBM (main)** ROC-AUC [95% CI] | PR-AUC (base rate) | precision@10% (lift) |
|---|---|---|---|---|---|
| GP01 | 0.697 | 0.805 | 0.792 [0.766, 0.821] | 0.225 (0.069) | 24.9% (3.6x) |
| GP02 | 0.746 | 0.808 | 0.795 [0.755, 0.835] | 0.234 (0.061) | 21.8% (3.6x) |
| GP03 | 0.856 | 0.902 | 0.906 [0.871, 0.938] | 0.575 (0.055) | 37.4% (6.8x) |
| GP04 | 0.821 | 0.848 | 0.844 [0.819, 0.870] | 0.644 (0.232) | 75.2% (3.2x) |

- **Prevalence baseline** (everyone gets the train rate): ROC-AUC 0.5 by definition. Both learned models clearly
  beat the rule score.
- **Why LightGBM stays the main model:** logistic regression matches it on GP02-GP04 and is slightly better on
  GP01 (paired bootstrap CI for the gap [-0.023, -0.004]). This is likely because the generator draws take-up from
  a logistic formula. We keep LightGBM because:
  - it handles missing data natively;
  - it gives the per-customer contributions used for reason codes;
  - it supports the bootstrap confidence measure.

  Tree models often do better on real data with more complex patterns, but we have **not** tested that. The
  choice was made once for all products, without using val.
- **Calibration:** isotonic vs sigmoid, fitted on out-of-fold train predictions and chosen by cross-validated
  Brier. Sigmoid won for all four products. Val Brier is 0.058, 0.052, 0.034 and 0.125 (GP01 to GP04).
- **No leakage signal:** no AUC is above 0.95, and results are in the range a pre-project learnability check
  predicted.

## 4. Confidence
Details: [confidence.md](confidence.md); distribution for the rules gate: [confidence_distribution.md](confidence_distribution.md)

- **Formula:** confidence = 0.5 x agreement + 0.5 x completeness.
  - **Agreement** = 1 - min(1, sd / 0.15) over 5 bootstrap LightGBMs (seeds 42-46). They use the main model's
    calibrator, because bootstrap duplicates would leak in cross-validated calibration.
  - **Completeness** = 1 minus fixed penalties for missing or conflicting data (product-specific). The same flags
    produce the data-quality codes.
- **What happened:**
  1. The first validation (thirds by confidence) passed: calibration error and Brier fell as confidence rose.
  2. But confidence was strongly negatively correlated with propensity (-0.50 to -0.68), because the spread of a
     probability is larger when the probability is larger. "High confidence" partly meant "low propensity".
  3. We tested a log-odds version, with its scale fixed in advance. It removed most of that correlation but
     passed our pre-set like-for-like rule (compare low vs high confidence within propensity quintiles) for only
     2 of 4 products.
  4. The original formula passed it for 3 of 4 (GP01-GP03), so we kept the original, as agreed before running it.
     **GP04 shows no like-for-like signal.** Part of the original's advantage is still the propensity effect.
- **Status:** confidence is a documented heuristic. Its completeness part encodes a reasonable policy; its
  agreement part is only weakly validated. Higher-propensity customers tend to get somewhat lower confidence.

## 5. Reason codes and evidence (FR7)
Details: [reason_codes.md](reason_codes.md)

- **When a code is emitted:** only if all three hold:
  - the code is on the product's fixed allowed list;
  - its features push this customer's propensity **up** (LightGBM `pred_contrib`);
  - its fixed condition holds (train 75th / 25th percentiles, not changed after seeing results).
  The top 3 codes are kept. Each code and each data-quality code carries a `contracts.schema.Evidence` item.
- **Coverage:** among the top 20% of **eligible** customers by propensity, the share with at least one reason
  code is 99.9% (GP01), 100.0% (GP02), 98.0% (GP03) and 88.1% (GP04). Customers without a code are shown with no
  specific reason; none is invented.
- `HOME_OWNER` is never emitted by ML. It is an eligibility fact from the rules gate.

## 6. Recommendation thresholds
Details: `artifacts/thresholds.json` (method written in the file)

Per product, on val customers for whom the product is applicable: the propensity threshold with the highest F1,
capped at recommending the top 20%.

| product | threshold | share recommended | precision | recall |
|---|---|---|---|---|
| GP01 | 0.137 | 13.2% | 23.0% | 44.4% |
| GP02 | 0.147 | 11.4% | 23.2% | 43.5% |
| GP03 | 0.171 | 6.5% | 51.3% | 61.1% |
| GP04 | 0.415 | 19.8% | 63.6% | 54.4% |

Propensity is not eligibility. The rules gate rules products out first.

## 7. Fairness check
Details: [propensity.md#fairness-check-validation-customers](propensity.md#fairness-check-validation-customers)

For each group (age band 18-34 / 35-54 / 55+, income band, region), among eligible val customers, the detailed
tables give:
- the number of customers and take-ups;
- observed take-up with a 95% Wilson interval, and the mean propensity;
- ROC-AUC with a 95% bootstrap CI.

A gap is called **real** only if it holds up against its interval; otherwise we say **too few customers to tell**.

- **Calibration** (is the mean propensity outside the observed rate's 95% interval?):

| product | group | eligible val customers | take-ups | predicted | observed [95% CI] | verdict |
|---|---|---|---|---|---|---|
| GP01 | East Midlands | 135 | 18 | 7.2% | 13.3% [8.6%, 20.1%] | real gap (under-predicted) |
| GP01 | Scotland | 307 | 13 | 7.8% | 4.2% [2.5%, 7.1%] | real gap, just outside (over-predicted) |
| GP03 | income 100k+ | 196 | 35 | 13.6% | 17.9% [13.1%, 23.8%] | too few customers to tell |
| GP04 | South West | 110 | 34 | 22.6% | 30.9% [23.0%, 40.1%] | real gap, just outside (under-predicted) |
| GP04 | Northern Ireland | 28 | 3 | 27.8% | 10.7% [3.7%, 27.2%] | real gap, just outside (over-predicted; very small group) |

- **AUC flags** (group AUC more than 0.05 below overall):
  - **Hold up** (the group's whole CI is below the overall AUC):
    - GP01 income 100k+ (0.645) and Scotland (0.660);
    - GP02 income 100k+ (0.696);
    - GP04 East Midlands (0.662). This one is only marginal: CI upper bound 0.834 against 0.844 overall, from
      51 customers.
  - **Too few customers to tell:** GP02 income 35-50k and 50-75k, South West, Yorkshire and the Humber; GP03
    income 100k+ and 35-50k.

  Lower AUC inside one income band is partly expected, because the grouping holds constant a signal the model
  ranks on.
- **Overall reading:** we computed 92 calibration intervals (23 groups x 4 products). By chance alone, about
  4.6 would exclude the true value; we found 4, three of them just outside. So the evidence for systematic
  unfairness is weak. Still, the groups above (especially GP01 East Midlands and Scotland) need human review
  before real use, because a miscalibrated group would be over- or under-recommended.
- Age, income and region are model inputs, and the synthetic labels depend on them, so different take-up rates
  between groups are expected.

## 8. Limitations

- **Synthetic data.** Labels come from a documented formula over visible behaviour, hidden traits and noise. Real
  performance will differ, and results are not comparable across teams.
- **Small positive counts.** GP03 has 95 validation take-ups, so CIs are wide.
- **Categoriser.** It was only tested against a closed merchant list. Real bank text needs real labelled data,
  and the hybrid fallback is not built yet.
- **Confidence** is a heuristic with weak validation of its agreement part (section 4).
- **Fairness.** The check is descriptive, with no CIs. Flagged groups and calibration gaps need human review. Age,
  income and region are used as inputs, which a real deployment would need to justify.
- **Not tested here.** Behaviour on real data, drift over time, and whether tree models would beat logistic
  regression on real patterns.
