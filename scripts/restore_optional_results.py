"""Materialise current optional API contracts from previously trained scores.

Run from the repository root: python -m scripts.restore_optional_results
No training, model unpickling, or changes to core product results are required.
"""
import hashlib
import json

import numpy as np
import pandas as pd

import config as C
from engine.factors import Factors
from models import optional as O


def main():
    directory = C.ROOT / "artifacts" / "optional"
    source = directory / "propensity_scores.csv"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["scores_sha256"]
    core = C.ROOT / "artifacts" / "features.csv"
    assert hashlib.sha256(core.read_bytes()).hexdigest() == manifest["core_features_sha256"]
    scores = pd.read_csv(source)
    feats = O.build_features()
    assert scores.groupby("product_id")["customer_id"].nunique().to_dict() == {
        "GP05": len(feats), "GP06": len(feats)}
    pct, factors = O.percentiles(feats, C.GENERATED_DIR), Factors.load()
    frames, thresholds = [], {}
    for pid in C.OPTIONAL_PRODUCTS:
        saved = scores[scores.product_id == pid]
        assert not saved.customer_id.duplicated().any()
        df = feats.merge(saved, on="customer_id", validate="one_to_one")
        assert df.threshold.nunique() == 1 and df.model_version.nunique() == 1
        _, dq = O.completeness(df, pid)
        # Only expose supported reasons backed by a positive saved contribution
        # and an observable fact; unfamiliar legacy reasons are never invented.
        contributions = np.zeros((len(df), len(O.FEATURES[pid])))
        for i, raw in enumerate(df.positive_drivers_json):
            for driver in json.loads(raw):
                if driver["feature"] in O.FEATURES[pid]:
                    contributions[i, O.FEATURES[pid].index(driver["feature"])] = driver["log_odds_contribution"]
        threshold = float(df.threshold.iloc[0])
        frames.append(O.score_all({"product": pid, "_df": df,
            "threshold": {"threshold": threshold}, "_prop": df.propensity.to_numpy(),
            "_conf": df.confidence.to_numpy(), "_dq": dq, "_contrib": contributions,
            "_version": df.model_version.iloc[0]}, pct, factors))
        thresholds[pid] = {"threshold": threshold}
    result = pd.concat(frames, ignore_index=True).sort_values(["customer_id", "product_id"])
    O.THRESHOLDS_JSON.write_text(json.dumps({"method": "Restored from saved calibrated scores",
        "confidence_min": O.CONFIDENCE_MIN, "products": thresholds}, indent=2))
    result.to_csv(O.RESULTS_CSV, index=False)
    print(f"Restored {len(result):,} optional assessments to {O.RESULTS_CSV.name}", flush=True)


if __name__ == "__main__":
    main()
