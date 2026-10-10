"""
Recommendation thresholds for the rules gate (P3): RECOMMENDED if propensity >= threshold
(and the product passed the eligibility rules), otherwise NOT_RECOMMENDED.

Method (per product): among VAL customers for whom the product is applicable, choose the propensity
threshold that maximises F1, subject to recommending at most the top 20% of them. Ties -> higher
threshold. Test data is never used.

Run:  python -m models.thresholds        (needs artifacts/propensity_scores.csv from models.predict --all)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from models import propensity as P

THRESHOLDS_JSON = P.ARTIFACTS / "thresholds.json"
MAX_SHARE = 0.20
METHOD = ("Per product, on validation customers for whom the product is applicable: the calibrated-propensity "
          "threshold that maximises F1 (take-up within the outcome window as the positive class), subject to "
          "recommending at most the top 20% of those customers. Ties go to the higher threshold. Fitted on the "
          "validation split only; the test split is never used.")


def choose_threshold(y: np.ndarray, p: np.ndarray, max_share: float = MAX_SHARE) -> dict:
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    # candidate = recommend everyone with propensity >= ps[i]; only the last index of each tied value is valid
    last_of_value = np.r_[ps[1:] != ps[:-1], True]
    cap = int(np.floor(max_share * len(ys)))
    valid = last_of_value & (k <= cap)
    precision, recall = tp / k, tp / max(1, ys.sum())
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0)
    f1 = np.where(valid, f1, -1)
    best = max(np.flatnonzero(f1 == f1.max()), key=lambda i: ps[i])        # tie -> higher threshold
    return {"threshold": float(ps[best]), "val_f1": float(f1[best]), "val_precision": float(precision[best]),
            "val_recall": float(recall[best]), "val_share_recommended": float(k[best] / len(ys)),
            "n_val_applicable": int(len(ys)), "n_val_take_ups": int(ys.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    args = ap.parse_args()
    s = pd.read_csv(P.SCORES_CSV, usecols=["customer_id", "product_id", "split", "propensity", "model_version"])
    lab = pd.read_csv(args.data / "labels_takeup.csv", usecols=["customer_id", "product_id", "applicable", "take_up"])
    v = s[s["split"] == "val"].merge(lab, on=["customer_id", "product_id"])
    v = v[v["applicable"].astype(bool)]
    out = {"method": METHOD, "max_share_recommended": MAX_SHARE, "outcome_window": f"2026-04-01 to {C.OUTCOME_END}",
           "products": {}}
    for prod, g in v.groupby("product_id"):
        out["products"][prod] = {**choose_threshold(g["take_up"].to_numpy(int), g["propensity"].to_numpy()),
                                 "model_version": g["model_version"].iloc[0]}
    THRESHOLDS_JSON.write_text(json.dumps(out, indent=2))
    print("\n=== Thresholds (val, applicable customers; max F1, at most top 20% recommended) ===")
    for prod, t in out["products"].items():
        print(f"{prod}: recommend if propensity >= {t['threshold']:.3f} -> {t['val_share_recommended']:.1%} recommended, "
              f"precision {t['val_precision']:.1%}, recall {t['val_recall']:.1%}, F1 {t['val_f1']:.3f} "
              f"({t['n_val_take_ups']} take-ups in {t['n_val_applicable']:,}).")
    print(f"Wrote {THRESHOLDS_JSON.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
