"""
tests/test_engine_rules.py — FR7 rules gate tests (approved decision table).

Every row of the decision matrix is pinned here: EV/no-EV, conflict,
home ownership, solar, product holds, paperless, unknown/paperless edge.
The gate must never rule out on NaN, must collect multiple codes, and every
code it emits must exist in contracts/reason_codes.py.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.reason_codes import RULE_OUT_CODES  # noqa: E402
from contracts.schema import Opportunity, OpportunityResult, Status  # noqa: E402
from engine.rules_gate import (  # noqa: E402
    PRODUCTS, gate_all, rules_gate,
)


def facts(**over):
    base = {
        "fuel_type": "petrol", "has_vehicle": 1, "annual_mileage": 10000,
        "flag_conflict_ev_fuel": 0, "home_owner": 1, "has_solar_pv": 0,
        "holds_gp01": 0, "holds_gp02": 0, "holds_gp03": 0,
        "paper_statements_last_month": 2.0,
        "flag_missing_energy": 0, "flag_missing_mileage": 0,
        "flag_missing_pref": 0, "flag_thin_history": 0,
        "flag_missing_demographics": 0,
    }
    base.update(over)
    return base


# (product, facts, expect_ruled_out, expect_codes, expect_review)
MATRIX = [
    # ---- GP01 ----
    ("GP01", facts(), False, [], False),
    ("GP01", facts(fuel_type="electric"), True, ["ALREADY_EV_OWNER"], False),
    ("GP01", facts(fuel_type="electric", flag_conflict_ev_fuel=1),
     False, [], True),
    ("GP01", facts(holds_gp01=1), True, ["ALREADY_HOLDS_PRODUCT"], False),
    ("GP01", facts(holds_gp01=1, fuel_type="electric"),
     True, ["ALREADY_EV_OWNER", "ALREADY_HOLDS_PRODUCT"], False),
    # no vehicle is NOT ruled out (ML scores low propensity)
    ("GP01", facts(fuel_type="none", has_vehicle=0), False, [], False),
    ("GP01", facts(has_vehicle=0), False, [], False),
    ("GP01", facts(fuel_type="diesel"), False, [], False),
    ("GP01", facts(fuel_type="hybrid"), False, [], False),
    # ---- GP02 ----
    ("GP02", facts(), False, [], False),
    ("GP02", facts(home_owner=0), True, ["NOT_HOME_OWNER"], False),
    ("GP02", facts(holds_gp02=1), True, ["ALREADY_HOLDS_PRODUCT"], False),
    ("GP02", facts(home_owner=0, holds_gp02=1),
     True, ["NOT_HOME_OWNER", "ALREADY_HOLDS_PRODUCT"], False),
    # ---- GP03 ----
    ("GP03", facts(), False, [], False),
    ("GP03", facts(home_owner=0), True, ["NOT_HOME_OWNER"], False),
    ("GP03", facts(has_solar_pv=1), True, ["EXISTING_SOLAR"], False),
    ("GP03", facts(has_solar_pv=0), False, [], False),
    ("GP03", facts(holds_gp03=1),
     True, ["ALREADY_HOLDS_PRODUCT", "EXISTING_SOLAR"], False),
    ("GP03", facts(home_owner=0, has_solar_pv=1),
     True, ["NOT_HOME_OWNER", "EXISTING_SOLAR"], False),
    # ---- GP04 ----
    ("GP04", facts(), False, [], False),
    ("GP04", facts(paper_statements_last_month=0), True, ["ALREADY_PAPERLESS"], False),
    ("GP04", facts(paper_statements_last_month=1), False, [], False),
    # unknown (NaN) must NOT rule out
    ("GP04", facts(paper_statements_last_month=None), False, [], False),
]


class TestDecisionMatrix:
    @pytest.mark.parametrize("product,f,ruled,codes,review", MATRIX,
                             ids=[f"{p}-{i}" for i, (p, *_r) in enumerate(MATRIX)])
    def test_matrix(self, product, f, ruled, codes, review):
        v = rules_gate(product, f)
        assert v.ruled_out is ruled
        assert v.rule_out_codes == codes
        assert v.needs_human_review is review
        for c in codes:
            assert c in RULE_OUT_CODES

    def test_all_codes_registered(self):
        for product, f, *_ in MATRIX:
            v = rules_gate(product, f)
            assert all(c in RULE_OUT_CODES for c in v.rule_out_codes)


class TestNaNSafety:
    def test_nan_home_owner_never_rules_out_gp02(self):
        v = rules_gate("GP02", facts(home_owner=None))
        assert not v.ruled_out

    def test_nan_solar_never_rules_out_gp03(self):
        v = rules_gate("GP03", facts(has_solar_pv=None))
        assert not v.ruled_out

    def test_nan_fuel_type_never_rules_out_gp01(self):
        v = rules_gate("GP01", facts(fuel_type=None, has_vehicle=None))
        assert not v.ruled_out

    def test_nan_holds_never_rules_out(self):
        for p in PRODUCTS:
            assert not rules_gate(p, facts(holds_gp01=None, holds_gp02=None,
                                           holds_gp03=None)).ruled_out


class TestDataQuality:
    def test_all_flags_map_to_codes(self):
        v = rules_gate("GP01", facts(
            flag_missing_energy=1, flag_missing_mileage=1,
            flag_missing_pref=1, flag_thin_history=1,
            flag_conflict_ev_fuel=1, flag_missing_demographics=1))
        assert v.data_quality_codes == [
            "MISSING_ENERGY_DATA", "MISSING_MILEAGE",
            "MISSING_SUSTAINABILITY_PREFERENCE", "THIN_TRANSACTION_HISTORY",
            "CONFLICT_EV_WITH_FUEL_SPEND", "MISSING_DEMOGRAPHICS"]

    def test_no_flags_no_codes(self):
        assert rules_gate("GP01", facts()).data_quality_codes == []

    def test_conflict_flags_human_review_and_dq(self):
        v = rules_gate("GP01", facts(fuel_type="electric",
                                     flag_conflict_ev_fuel=1))
        assert v.needs_human_review
        assert "CONFLICT_EV_WITH_FUEL_SPEND" in v.data_quality_codes
        assert not v.ruled_out


class TestAPI:
    def test_unknown_product_raises(self):
        with pytest.raises(ValueError, match="unknown product_id"):
            rules_gate("GP99", facts())

    def test_gate_all_covers_four_products(self):
        g = gate_all(facts(home_owner=0))
        assert set(g) == {"GP01", "GP02", "GP03", "GP04"}
        assert g["GP02"].ruled_out and g["GP03"].ruled_out
        assert not g["GP01"].ruled_out

    def test_verdict_maps_to_contract_opportunity_result(self):
        # a RULED_OUT verdict + ML fields must satisfy the frozen contract
        v = rules_gate("GP03", facts(has_solar_pv=1))
        res = OpportunityResult(
            opportunity=v.opportunity, product_id=v.product_id,
            status=Status.RULED_OUT,
            rule_out_codes=v.rule_out_codes,
            data_quality_codes=v.data_quality_codes,
            needs_human_review=v.needs_human_review,
        )
        assert res.status == Status.RULED_OUT
        assert res.action is None

    def test_opportunity_mapping(self):
        assert rules_gate("GP01", facts()).opportunity == Opportunity.EV_FINANCE
        assert rules_gate("GP02", facts()).opportunity == Opportunity.GREEN_HOME
        assert rules_gate("GP03", facts()).opportunity == Opportunity.SOLAR_FINANCE
        assert rules_gate("GP04", facts()).opportunity == Opportunity.PAPERLESS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
