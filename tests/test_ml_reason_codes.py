"""Tests for reason codes, evidence, predict.Scorer and thresholds. Run: pytest tests/test_ml_reason_codes.py"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts.reason_codes import DATA_QUALITY_CODES, REASON_CODES  # noqa: E402
from contracts.schema import Evidence  # noqa: E402
from models import confidence as K  # noqa: E402
from models import features_standin as F  # noqa: E402
from models import propensity as P  # noqa: E402
from models import reason_codes_ml as R  # noqa: E402
from models import thresholds as T  # noqa: E402
from models.predict import Scorer  # noqa: E402


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Small end-to-end run: data -> features -> 4 models -> bootstraps -> percentiles -> scores."""
    tmp = tmp_path_factory.mktemp("rc")
    data = tmp / "data"
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic.py"), "--n", "1500", "--out", str(data)],
                   check=True, capture_output=True)
    feats_csv = tmp / "features.csv"
    feats = F.build(data, "true")
    feats.to_csv(feats_csv, index=False)
    P.MODEL_DIR, P.FIG_DIR = tmp / "models", tmp / "figures"
    P.FIG_DIR.mkdir()
    for prod in P.FEATURES:
        P.run_product(prod, data, feats_csv)
        K.run_product(prod, data, feats_csv)
    pct = R.fit_percentiles(feats, pd.read_csv(data / "splits.csv"))
    (P.MODEL_DIR / "percentiles.json").write_text(json.dumps(pct))
    scorer = Scorer(model_dir=P.MODEL_DIR, features_csv=feats_csv)
    return {"data": data, "feats": feats, "pct": pct, "scorer": scorer, "scores": scorer.score(feats)}


def test_codes_only_from_allowed_list(pipeline):
    s = pipeline["scores"]
    for prod, g in s.groupby("product_id"):
        emitted = {c for v in g["reason_codes"] for c in json.loads(v)}
        assert emitted <= set(R.ALLOWED[prod]), (prod, emitted - set(R.ALLOWED[prod]))
        assert emitted <= set(REASON_CODES)
        assert "HOME_OWNER" not in emitted
        dq = {c for v in g["data_quality_codes"] for c in json.loads(v)}
        assert dq <= set(DATA_QUALITY_CODES)


def test_codes_have_true_condition_and_positive_contribution(pipeline):
    f, scorer = pipeline["feats"].reset_index(drop=True), pipeline["scorer"]
    cond = R.conditions(f, scorer.pct)
    s = pipeline["scores"]
    for prod in P.FEATURES:
        art = scorer.models[prod]
        x = P.to_model_frame(f, art["features"], art["categorical_levels"])
        contrib = R.code_contributions(art["model"].predict(x, pred_contrib=True)[:, :-1], art["features"], prod)
        codes = s[s["product_id"] == prod]["reason_codes"].map(json.loads).to_list()
        for i, cs in enumerate(codes):
            assert len(cs) <= R.TOP_K
            for c in cs:
                assert cond.loc[i, c], (prod, i, c)
                assert contrib.loc[i, c] > 0, (prod, i, c)
            vals = [contrib.loc[i, c] for c in cs]
            assert vals == sorted(vals, reverse=True)


def test_evidence_matches_schema_and_codes(pipeline):
    s = pipeline["scores"].sample(400, random_state=0)
    for _, r in s.iterrows():
        ev = json.loads(r["evidence_json"])
        for e in ev:
            Evidence.model_validate(e)
        assert [e["code"] for e in ev] == json.loads(r["reason_codes"]) + json.loads(r["data_quality_codes"])


def test_scores_in_range_and_versioned(pipeline):
    s = pipeline["scores"]
    for col in ("propensity", "confidence", "agreement", "completeness"):
        assert s[col].between(0, 1).all(), col
    assert set(s["model_version"]) == {f"{p.lower()}-lgbm-v1" for p in P.FEATURES}
    assert len(s) == 4 * len(pipeline["feats"])


def test_score_customer_returns_parsed_records(pipeline):
    cid = pipeline["feats"]["customer_id"].iloc[3]
    recs = pipeline["scorer"].score_customer(cid)
    assert [r["product_id"] for r in recs] == list(P.FEATURES)
    assert all(isinstance(r["reason_codes"], list) and isinstance(r["evidence_json"], list) for r in recs)


def test_percentiles_fit_on_train_only(pipeline):
    spl = pd.read_csv(pipeline["data"] / "splits.csv")
    assert pipeline["pct"]["n_train_rows"] == int((spl["split"] == "train").sum())


def test_threshold_respects_cap_and_ties():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    p = np.array([.9, .8, .8, .7, .6, .5, .4, .3, .2, .1])
    t = T.choose_threshold(y, p, max_share=0.2)
    assert t["threshold"] == pytest.approx(0.9)          # top 2 would split the tied 0.8s, so only top 1 is valid
    assert t["val_share_recommended"] <= 0.2
    t = T.choose_threshold(y, p, max_share=0.4)
    assert t["val_share_recommended"] <= 0.4 and t["threshold"] in (0.9, 0.8, 0.7)


def test_scorer_missing_column_gives_clear_error(pipeline):
    """Adapted from Teja's version: the API scorer rejects rows with missing columns instead of a KeyError."""
    rows = pipeline["feats"].head(3).drop(columns=["annual_mileage", "region"])
    with pytest.raises(ValueError, match=r"Missing columns in features passed to Scorer") as err:
        pipeline["scorer"].score(rows)
    assert "annual_mileage" in str(err.value) and "region" in str(err.value)
