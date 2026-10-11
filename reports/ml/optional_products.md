# Optional products: GP05 Green Investments, GP06 Green Loans

Built separately from the four required products (`python -m models.optional`); GP01-GP04 results are unchanged. Same method: LightGBM with CV-chosen trees, out-of-fold calibration, bootstrap confidence, max-F1 threshold capped at the top 20%, reason codes only when they are true facts.

Labels are synthetic (generated with their own random stream, `data/generate_synthetic.py`, `optional_labels`). Metrics are on the validation split; the test split is not used.

| Product | Applicable | Val take-up | LightGBM ROC-AUC [95% CI] | PR-AUC [95% CI] | Logistic ROC-AUC | Brier (LGBM) | Threshold | Val precision | Val recall |
|---|---|---|---|---|---|---|---|---|---|
| GP05 GREEN_INVESTMENTS | 20,000 | 0.066 | 0.865 [0.839, 0.888] | 0.372 [0.308, 0.449] | 0.865 | 0.0505 | 0.165 | 0.303 | 0.558 |
| GP06 GREEN_LOANS | 19,568 | 0.053 | 0.752 [0.713, 0.791] | 0.188 [0.142, 0.256] | 0.750 | 0.0473 | 0.128 | 0.205 | 0.357 |

## Status counts (all customers)

| Product | RECOMMENDED | NOT_RECOMMENDED | RULED_OUT | INSUFFICIENT_DATA |
|---|---|---|---|---|
| GP05 | 2,062 | 17,846 | 0 | 92 |
| GP06 | 1,793 | 17,746 | 432 | 29 |

## Top features (gain share)

- **GP05**: has_investments 0.26, income_band_ord 0.17, savings_investment_balance 0.16, digital_txn_mean 0.16, sustainability_pref_ord 0.13
- **GP06**: spend_home_improvement_12m 0.53, age 0.11, sustainability_pref_ord 0.11, shared_bike_trips_12m 0.08, income_band_ord 0.07

## Impact

- **GP05**: no number, ever. Avoided or financed emissions of an investment depend on the fund's holdings and attribution (PCAF financed-emissions standard); fund holdings are not in our data, so no number is given.
- **GP06**: a number only for home owners with home-improvement spending, reusing the deterministic Green Home calculation. Assumes the green loan funds the same retrofit measures as the Green Home product; the real purpose is only known at application. Recommended GP06 customers with a number: 1,644 of 1,793.
- **Rule-out**: GP06 needs a visible green purpose (home-improvement spending or shared-bike trips); otherwise RULED_OUT with `NO_ELIGIBLE_USE_CASE`. GP05 has no data rule-out.
