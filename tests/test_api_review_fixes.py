"""Regression tests for the API review fixes (customer-facing text, actions, product-level data-quality codes).
Run: pytest tests/test_api_review_fixes.py"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from contracts.schema import EXAMPLE, CustomerRecommendation, ImpactEstimate  # noqa: E402
from engine import recommender as RE  # noqa: E402
from llm.facts import _impact_display, _method_sentence, build_facts  # noqa: E402
from llm.templates import generate_template_response  # noqa: E402
from models.confidence import PENALTIES  # noqa: E402


def energy(value=2966.7):
    return ImpactEstimate(metric="energy_kwh", value=value, unit="kWh", status="OK", formula="x", inputs={})


def test_actions_come_from_reference_file():
    ref = pd.read_csv(C.REFERENCE_DIR / "green_products.csv")
    assert RE.ACTION == dict(zip(ref["product_id"], ref["customer_action"]))
    assert RE.ACTION["GP01"] == "Explore EV options" and RE.ACTION["GP04"] == "Go paperless"


def test_product_dq_codes_match_confidence_penalties():
    for pid, pen in PENALTIES.items():
        assert RE.DQ_RELEVANT[pid] == {code for _, code in pen.values()}, pid


def test_energy_wording_is_product_specific():
    ev, home, solar = (_impact_display(energy(), p) for p in ("GP01", "GP02", "GP03"))
    assert "needed to charge the EV" in ev and "saved" not in ev          # EV charging is added demand
    assert "saved" in home
    assert "generated" in solar and "saved" not in solar
    assert "Electricity needed" in _method_sentence(energy(), "GP01")


def test_template_text_is_plain_english():
    rec = CustomerRecommendation.model_validate(EXAMPLE)
    ins = generate_template_response(rec)["insights"][0]
    text = ins["explanation"]
    assert "_" not in text and "12m" not in text, text                    # no raw feature names
    assert "EV finance" in text and "ev finance" not in text
    assert "£" in text                                                    # GBP shown as money
    impact = ins["impact_text"]
    assert impact.endswith(".") and not re.search(r"\) [A-Z]", impact), impact   # sentences separated


def test_facts_text_uses_same_wording_for_the_llm():
    facts = build_facts(CustomerRecommendation.model_validate(EXAMPLE))
    assert "kWh saved" not in facts and "_12m" not in facts.split("EVIDENCE:")[-1].split("\n")[0]


def test_number_extraction_ignores_sentence_full_stop():
    from llm.facts import extract_facts_numbers
    from llm.grounding import _extract_numbers
    for fn in (_extract_numbers, extract_facts_numbers):
        assert fn("about £3,200.") == {"3200"}
        assert fn("1,630 kg and 2.5 kWh.") == {"1630", "2.5"}


def test_eval_case_green_home_template_is_grounded():
    import json
    from llm.grounding import check
    d = json.loads((ROOT / "llm" / "eval_cases" / "10_recommended_green_home.json").read_text())
    rec = CustomerRecommendation.model_validate(d["recommendation"])
    assert check(generate_template_response(rec), rec, build_facts(rec)) == []
