"""
Split utilities — loads the fixed customer-level splits and partitions
any customer-keyed DataFrame into train / val / test.

Usage:
    from pipeline.splits import get_split_ids, split_dataframe

    train_ids = get_split_ids("train")
    train_df, val_df, test_df = split_dataframe(df, id_col="customer_id")

Rules (from README):
- Use splits.csv. Never re-split.
- Fit scalers/encoders/thresholds on train only.
- Calibration and threshold selection on val.
- Test used ONLY for final predictions (deliverable I).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


SplitName = Literal["train", "val", "test"]


@lru_cache(maxsize=1)
def _load_splits() -> pd.DataFrame:
    """Load splits.csv once and cache it."""
    path = C.GENERATED_DIR / "splits.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"splits.csv not found at {path}. "
            "Run `python data/generate_synthetic.py` first."
        )
    return pd.read_csv(path)


def get_split_ids(split: SplitName) -> set[str]:
    """Return the set of customer_ids belonging to the given split."""
    df = _load_splits()
    return set(df.loc[df["split"] == split, "customer_id"])


def get_all_splits() -> dict[str, set[str]]:
    """Return a dict mapping each split name to its customer_id set."""
    return {s: get_split_ids(s) for s in ("train", "val", "test")}


def split_dataframe(
    df: pd.DataFrame,
    id_col: str = "customer_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Partition a DataFrame into (train, val, test) using the fixed splits.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a column named `id_col` with customer IDs.
    id_col : str
        Column name containing customer IDs (default: "customer_id").

    Returns
    -------
    tuple of (train_df, val_df, test_df)
        Each is a copy filtered to the corresponding split.
        Rows whose customer_id is not in splits.csv are dropped with a warning.
    """
    splits = _load_splits().set_index("customer_id")["split"]
    mapped = df[id_col].map(splits)

    n_unmapped = mapped.isna().sum()
    if n_unmapped > 0:
        print(f"WARNING split_dataframe: {n_unmapped} rows with customer_id not in splits.csv -- dropped.")

    return (
        df[mapped == "train"].copy(),
        df[mapped == "val"].copy(),
        df[mapped == "test"].copy(),
    )


def split_counts() -> dict[str, int]:
    """Return {split_name: count} for quick sanity checks."""
    df = _load_splits()
    return df["split"].value_counts().to_dict()


# ---------- Quick self-test ----------
if __name__ == "__main__":
    counts = split_counts()
    print(f"Split counts: {counts}")
    assert counts["train"] == 14_000, f"Expected 14,000 train, got {counts['train']}"
    assert counts["val"] == 3_000, f"Expected 3,000 val, got {counts['val']}"
    assert counts["test"] == 3_000, f"Expected 3,000 test, got {counts['test']}"

    # Verify no overlap
    all_splits = get_all_splits()
    assert all_splits["train"].isdisjoint(all_splits["val"]), "train/val overlap!"
    assert all_splits["train"].isdisjoint(all_splits["test"]), "train/test overlap!"
    assert all_splits["val"].isdisjoint(all_splits["test"]), "val/test overlap!"

    # Test split_dataframe on a small example
    sample = pd.DataFrame({"customer_id": ["C10000", "C10003", "C10007", "C99999"]})
    tr, va, te = split_dataframe(sample)
    print(f"Sample split: train={len(tr)}, val={len(va)}, test={len(te)}")
    print("OK splits.py self-test passed.")
