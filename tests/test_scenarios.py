"""
tests/test_scenarios.py — scenario-catalog coverage (Section 9).

Loads data/generated/scenario_catalog.csv and checks the ENGINE's behaviour
for every scenario type against real artifacts/features.csv + real DESNZ
factors. Statuses only (no pinned values): these tests must survive factor
refreshes but catch any gate/carbon regression on the cases judges will try.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from engine.factors import Factors  # noqa: E402
from engine.inputs import load_features  # noqa: E402
from engine.recommender import (  # noqa: E402
    load_scorer, load_thresholds, recommend_one,
)  # noqa: E402

SAMPLE = 25  # customers checked per scenario
FEATURES = C.ROOT / "artifacts" / "features.csv"
CATALOG = C.GENERATED_DIR / "scenario_catalog.csv"

# scenario -> expectations checked per sampled customer.
# Customers can carry SEVERAL attributes at once (e.g. a conflict customer who
# also already holds GP01). Expectations are therefore conditional:
#   ruled:            product -> rule_out codes that MUST appear
#   forbidden_codes:  product -> codes that must NEVER appear for this scenario
#   if_not_ruled:     product -> emissions status required when not ruled out
#   gp01_review:      GP01 needs_human_review must be True
#   *_impact_na:      if the product IS ruled out, impact must be NOT_APPLICABLE
#   dq:               customer-level data quality code that must appear
EXPECT = {
    "ALREADY_PAPERLESS": {
        "ruled": {"GP04": ["ALREADY_PAPERLESS"]},
        "gp04_impact_na": True,
    },
    "RULED_OUT_EV_OWNER": {
        "ruled": {"GP01": ["ALREADY_EV_OWNER"]},
    },
    "RULED_OUT_EXISTING_SOLAR": {
        "ruled": {"GP03": ["EXISTING_SOLAR"]},
    },
    "RULED_OUT_RENTER_HIGH_ELECTRICITY": {
        "ruled": {"GP02": ["NOT_HOME_OWNER"]},
    },
    "NO_VEHICLE": {
        "forbidden_codes": {"GP01": ["ALREADY_EV_OWNER"]},
        "gp01_if_not_ruled_impact_na": True,
    },
    "MISSING_MILEAGE": {
        "if_not_ruled": {"GP01": "INSUFFICIENT_DATA"},
        "dq": "MISSING_MILEAGE",
    },
    "MISSING_ENERGY_DATA": {
        "if_not_ruled": {"GP02": "INSUFFICIENT_DATA"},
        "dq": "MISSING_ENERGY_DATA",
    },
    "MISSING_SUSTAINABILITY_PREFERENCE": {
        "dq": "MISSING_SUSTAINABILITY_PREFERENCE",
    },
    "THIN_TRANSACTION_HISTORY": {
        "dq": "THIN_TRANSACTION_HISTORY",
    },
    "CONFLICT_EV_WITH_FUEL_SPEND": {
        # a conflict is never resolved by claiming the customer already owns
        # an EV — that code must not appear; review flag always set
        "forbidden_codes": {"GP01": ["ALREADY_EV_OWNER"]},
        "if_not_ruled": {"GP01": "INSUFFICIENT_DATA"},
        "gp01_review": True,
        "dq": "CONFLICT_EV_WITH_FUEL_SPEND",
    },
}


def _em_status(op) -> str:
    for e in op.impact:
        if e.metric == "emissions_kg_co2e":
            return e.status
    return "MISSING"


@pytest.fixture(scope="module")
def env():
    if not FEATURES.exists() or not CATALOG.exists():
        pytest.skip("features.csv or scenario_catalog.csv missing; "
                    "generate data + run models.features_standin first")
    frame = load_features(FEATURES, data_dir=C.GENERATED_DIR)
    catalog = pd.read_csv(CATALOG, dtype=str)
    facts_idx = {cid: f for cid, f in frame.iter_facts()}
    splits = {}
    sp = C.GENERATED_DIR / "splits.csv"
    if sp.exists():
        sdf = pd.read_csv(sp, dtype=str)
        splits = dict(zip(sdf["customer_id"], sdf["split"]))
    # real scores/thresholds when built (models.predict + models.thresholds);
    # gate/carbon/DQ assertions are score-independent either way
    return {"facts": facts_idx, "catalog": catalog, "factors": Factors.load(),
            "splits": splits, "scorer": load_scorer(),
            "thresholds": load_thresholds()}


def _sample(env, scenario: str) -> list[str]:
    ids = env["catalog"].loc[env["catalog"]["scenario"] == scenario,
                             "customer_id"].tolist()
    return ids[:SAMPLE]


def test_catalog_covers_all_expected_scenarios(env):
    present = set(env["catalog"]["scenario"].unique())
    missing = set(EXPECT) - present
    assert not missing, f"catalog missing scenarios: {missing}"


@pytest.mark.parametrize("scenario", sorted(EXPECT))
def test_scenario(env, scenario):
    exp = EXPECT[scenario]
    ids = _sample(env, scenario)
    assert ids, f"no customers in catalog for {scenario}"
    for cid in ids:
        f = env["facts"][cid]
        scores = env["scorer"](f) if env["scorer"] else None
        rec = recommend_one(f, env["factors"], scores=scores, customer_id=cid,
                            thresholds=env["thresholds"])
        ops = {o.product_id: o for o in rec.opportunities}

        for pid, codes in exp.get("ruled", {}).items():
            assert ops[pid].status.value == "RULED_OUT", (
                f"{cid} {scenario}: {pid} should be RULED_OUT")
            for c in codes:
                assert c in ops[pid].rule_out_codes, (
                    f"{cid} {scenario}: {pid} missing {c} in "
                    f"{ops[pid].rule_out_codes}")
        for pid, forbidden in exp.get("forbidden_codes", {}).items():
            for c in forbidden:
                assert c not in ops[pid].rule_out_codes, (
                    f"{cid} {scenario}: {pid} must not carry {c} "
                    f"({ops[pid].rule_out_codes})")
        for pid, want_status in exp.get("if_not_ruled", {}).items():
            if ops[pid].status.value != "RULED_OUT":
                assert _em_status(ops[pid]) == want_status, (
                    f"{cid} {scenario}: {pid} emissions should be "
                    f"{want_status}, got {_em_status(ops[pid])}")
        if exp.get("gp01_if_not_ruled_impact_na") and \
                ops["GP01"].status.value != "RULED_OUT":
            for e in ops["GP01"].impact:
                assert e.status == "NOT_APPLICABLE" and e.value is None, (
                    f"{cid} {scenario}: GP01 without vehicle must not "
                    f"compute impact")
        if exp.get("gp01_review"):
            assert ops["GP01"].needs_human_review, f"{cid}: review flag lost"
        if exp.get("gp04_impact_na"):
            assert ops["GP04"].status.value == "RULED_OUT"
            for e in ops["GP04"].impact:
                assert e.status == "NOT_APPLICABLE"
        if "dq" in exp:
            assert exp["dq"] in rec.customer_data_quality_codes, (
                f"{cid} {scenario}: {exp['dq']} not in "
                f"{rec.customer_data_quality_codes}")


def test_scenario_split_matches_splits_csv(env):
    cat = env["catalog"]
    both = cat.merge(pd.read_csv(C.GENERATED_DIR / "splits.csv", dtype=str),
                     on="customer_id", suffixes=("_cat", "_csv"))
    assert (both["split_cat"] == both["split_csv"]).all()


def test_conflict_never_auto_ruled_out_as_ev_owner(env):
    """Conflict customers: review flag set; never 'already an EV' rule-out.

    They may still be ruled out for an UNRELATED reason (already holds the
    product) — that is correct gate behaviour. With real scores they can be
    RECOMMENDED/NOT_RECOMMENDED, but needs_human_review must stay True so
    P4/P5 can hold the message for a human.
    """
    ids = _sample(env, "CONFLICT_EV_WITH_FUEL_SPEND")
    for cid in ids:
        f = env["facts"][cid]
        scores = env["scorer"](f) if env["scorer"] else None
        rec = recommend_one(f, env["factors"], scores=scores, customer_id=cid,
                            thresholds=env["thresholds"])
        gp01 = [o for o in rec.opportunities if o.product_id == "GP01"][0]
        assert "ALREADY_EV_OWNER" not in gp01.rule_out_codes
        assert gp01.needs_human_review
        assert "CONFLICT_EV_WITH_FUEL_SPEND" in rec.customer_data_quality_codes
        if scores and not gp01.rule_out_codes:
            assert gp01.status.value in ("RECOMMENDED", "NOT_RECOMMENDED",
                                         "INSUFFICIENT_DATA")


def test_every_customer_in_catalog_has_facts(env):
    unknown = [cid for cid in env["catalog"]["customer_id"].unique()
               if cid not in env["facts"]]
    assert not unknown, f"catalog customers missing from features: {unknown[:5]}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
