"""Tests for the transaction categoriser (models/txn_classifier.py). Run: pytest tests/test_ml_txn.py"""
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from models import txn_classifier as T  # noqa: E402


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic.py"), "--n", "300", "--out", str(out)],
                   check=True, capture_output=True)
    return out


@pytest.mark.parametrize("raw, norm, refund", [
    ("CONTACTLESS TESCO PFS 9735 ON 04-05", "TESCO PFS", False),
    ("REFUND BP PULSE", "BP PULSE", True),
    ("DIRECT DEBIT OCTOPUS ENERGY ELEC 37438124", "OCTOPUS ENERGY ELEC", False),
    ("Card Payment To Lime*Ride Exeter", "LIME*RIDE EXETER", False),
    ("DDR BT GROUP 46264955", "BT GROUP", False),
    ("VIS UBER *TRIP 6783 ON 05-04", "UBER *TRIP", False),
])
def test_normaliser(raw, norm, refund):
    got, is_refund = T.normalise_series(pd.Series([raw]))
    assert got.iloc[0] == norm
    assert bool(is_refund.iloc[0]) is refund


def test_keyword_rule_order():
    norm, _ = T.normalise_series(pd.Series(["BP PULSE", "BP", "DART CHARGE", "BRITISH GAS SERVICES",
                                            "BRITISH GAS GAS SUPPLY", "BRITISH GAS"]))
    assert list(T.keyword_predict(norm)) == ["Electricity", "Fuel", "Automotive", "Home Improvement",
                                             "Gas", "Utilities"]


def test_training_uses_only_train_customers(tiny_data):
    rows, uniq = T.load(tiny_data)
    splits = pd.read_csv(tiny_data / "splits.csv")
    tx = pd.read_csv(tiny_data / "transactions.csv", usecols=["customer_id"])
    n_train_tx = tx["customer_id"].isin(splits.loc[splits["split"] == "train", "customer_id"]).sum()
    tr = T.counts_by(rows, uniq, rows["split"].eq("train"))
    assert tr["n"].sum() == n_train_tx
    # one category per normalised string (normalisation never merges categories)
    assert rows.groupby("norm_id")["category"].nunique().max() == 1


def test_predictions_are_valid_categories(tiny_data):
    rows, uniq = T.load(tiny_data)
    tr = T.counts_by(rows, uniq, rows["split"].eq("train"))
    model = T.make_model(1.0).fit(tr["norm"], tr["category"], clf__sample_weight=tr["n"].to_numpy(float))
    pred = model.predict(uniq["norm"])
    assert set(pred) <= set(C.CATEGORIES)
    assert set(T.keyword_predict(uniq["norm"])) <= set(C.CATEGORIES)


def test_saved_model_trained_on_train_split_only():
    path = ROOT / "artifacts" / "txn_classifier.joblib"
    if not path.exists():
        pytest.skip("run python -m models.txn_classifier first")
    art = joblib.load(path)
    if "n_train_transactions" not in art:
        pytest.skip("artifact predates the stored train count; rerun the classifier")
    data = Path(art["data_dir"])
    splits = pd.read_csv(data / "splits.csv")
    tx = pd.read_csv(data / "transactions.csv", usecols=["customer_id"])
    n_train_tx = tx["customer_id"].isin(splits.loc[splits["split"] == "train", "customer_id"]).sum()
    assert art["n_train_transactions"] == n_train_tx
    assert art["normalise_version"] == T.NORMALISE_VERSION


def test_no_model_code_reads_private_data():
    for py in (ROOT / "models").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "_private" not in text and "PRIVATE_DIR" not in text, f"{py.name} references hidden ground truth"
