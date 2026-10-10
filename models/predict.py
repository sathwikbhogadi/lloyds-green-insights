"""
Inference for the API and for the batch scores file. Loads every model once.

For each customer and product (GP01-GP04): calibrated propensity, confidence (+ agreement and
completeness), reason codes, data-quality codes and evidence. It does NOT apply eligibility rules or
thresholds: the rules gate (P3) decides RULED_OUT / RECOMMENDED / NOT_RECOMMENDED / INSUFFICIENT_DATA.

  from models.predict import Scorer
  scorer = Scorer()                               # load once (e.g. at API start-up)
  rows = scorer.score_customer("C10001")          # list of 4 dicts, one per product
  df = scorer.score(features_df)                  # any features rows (features_spec.md columns)

Run:  python -m models.predict --customer C10001           (print one customer)
      python -m models.predict --all                       (write artifacts/propensity_scores.csv)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config as C
from models import confidence as K
from models import propensity as P
from models import reason_codes_ml as R

MODEL_VERSION = "v1"
COLUMNS = ["customer_id", "product_id", "split", "propensity", "propensity_uncalibrated", "confidence",
           "agreement", "completeness", "reason_codes", "data_quality_codes", "evidence_json", "model_version"]


class Scorer:
    def __init__(self, model_dir: Path = P.MODEL_DIR, features_csv: Path | None = P.ARTIFACTS / "features.csv"):
        self.models = {p: joblib.load(model_dir / f"{p}_lgbm.joblib") for p in P.FEATURES}
        self.boot = {p: joblib.load(model_dir / f"{p}_boot.joblib")["models"] for p in P.FEATURES}
        self.pct = R.load_percentiles(model_dir / "percentiles.json")
        self._features_csv = features_csv
        self._features = None

    @property
    def features(self) -> pd.DataFrame:
        if self._features is None:
            self._features = pd.read_csv(self._features_csv).set_index("customer_id", drop=False)
        return self._features

    def score_product(self, f: pd.DataFrame, product: str) -> pd.DataFrame:
        art = self.models[product]
        x = P.to_model_frame(f, art["features"], art["categorical_levels"])
        raw = art["model"].predict_proba(x)[:, 1]
        cal = art["calibrator"]
        agree, _ = K.agreement(K.bootstrap_preds(self.boot[product], cal, x))
        complete, dq = K.completeness(f, product)
        contrib = art["model"].predict(x, pred_contrib=True)[:, :-1]          # last column = bias
        codes = R.select_codes(R.code_contributions(contrib, art["features"], product),
                               R.conditions(f, self.pct).reset_index(drop=True), product)
        rows = R.with_derived(f).reset_index(drop=True)
        evidence = [json.dumps(R.evidence_for(rows.iloc[i], codes[i], dq[i], self.pct)) for i in range(len(f))]
        return pd.DataFrame({
            "customer_id": f["customer_id"].to_numpy(), "product_id": product,
            "propensity": np.round(cal.predict(raw), 6), "propensity_uncalibrated": np.round(raw, 6),
            "confidence": np.round(K.combine(agree, complete), 4), "agreement": np.round(agree, 4),
            "completeness": np.round(complete, 4),
            "reason_codes": [json.dumps(c) for c in codes], "data_quality_codes": [json.dumps(c) for c in dq],
            "evidence_json": evidence, "model_version": f"{product.lower()}-lgbm-{MODEL_VERSION}",
        })

    def score(self, f: pd.DataFrame) -> pd.DataFrame:
        f = f.reset_index(drop=True)
        return pd.concat([self.score_product(f, p) for p in P.FEATURES], ignore_index=True)

    def score_customer(self, customer_id: str) -> list[dict]:
        if customer_id not in self.features.index:
            raise KeyError(f"unknown customer_id {customer_id}")
        out = self.score(self.features.loc[[customer_id]])
        records = out.to_dict("records")
        for r in records:
            for col in ("reason_codes", "data_quality_codes", "evidence_json"):
                r[col] = json.loads(r[col])
        return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--customer")
    ap.add_argument("--all", action="store_true", help="score every customer -> artifacts/propensity_scores.csv")
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    ap.add_argument("--features", type=Path, default=P.ARTIFACTS / "features.csv")
    args = ap.parse_args()
    t0 = time.time()
    scorer = Scorer(features_csv=args.features)
    print(f"Loaded models in {time.time() - t0:.1f}s")

    if args.customer:
        t1 = time.time()
        recs = scorer.score_customer(args.customer)
        ms = (time.time() - t1) * 1000
        for r in recs:
            print(f"{r['product_id']}: propensity {r['propensity']:.3f}, confidence {r['confidence']:.2f}, "
                  f"reasons {r['reason_codes']}, data quality {r['data_quality_codes']}")
        print(json.dumps(recs[0]["evidence_json"], indent=1)[:1200])
        print(f"Scored 1 customer x 4 products in {ms:.0f} ms (models already loaded).")

    if args.all:
        f = scorer.features.reset_index(drop=True)
        out = scorer.score(f)
        out = out.merge(pd.read_csv(args.data / "splits.csv"), on="customer_id", how="left")[COLUMNS]
        out = out.sort_values(["customer_id", "product_id"]).reset_index(drop=True)
        out.to_csv(P.SCORES_CSV, index=False)
        cov = R.coverage_report(P.SCORES_CSV, P.REPORT_DIR / "reason_codes.md", args.features)
        print(f"\n=== Scores: {len(out):,} rows ({out['customer_id'].nunique():,} customers x 4 products) -> "
              f"{P.SCORES_CSV.relative_to(C.ROOT)} in {time.time() - t0:.0f}s ===")
        print("Reason-code coverage (top 20% of ELIGIBLE customers by propensity):")
        for line in [x for x in cov if x.startswith("| GP")][:4]:
            print("  " + line)


if __name__ == "__main__":
    from models.predict import main as _main
    _main()
