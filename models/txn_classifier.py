"""
Transaction categoriser (FR2).

Assigns every transaction exactly one of config.CATEGORIES from the merchant
text alone (see data/reference/category_boundaries.md).

  Baseline : ordered keyword rules (written from the boundary document).
  Model    : TF-IDF on character n-grams + class-balanced logistic regression.

Train = transactions of TRAIN customers only (splits.csv). Report = VAL customers.
Strings are normalised and de-duplicated first, so 4.4M rows become a few
thousand unique strings (trained with sample_weight = count).

Run:  python -m models.txn_classifier                       (full data)
      python -m models.txn_classifier --data data/generated_small
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import config as C

ARTIFACTS = C.ROOT / "artifacts"
REPORT_DIR = C.ROOT / "reports" / "ml"
FIG_DIR = REPORT_DIR / "figures"
UNSEEN_CSV = Path(__file__).with_name("unseen_merchants.csv")
CATS = list(C.CATEGORIES)

# =============================================================================
# 1. Normalisation
# =============================================================================
NORMALISE_VERSION = 1
_REFUND = re.compile(r"^REFUND\s+")
_PREFIX = re.compile(r"^(?:CARD PAYMENT TO|DIRECT DEBIT|CONTACTLESS|DDR|DD|POS|VIS)\s+")
_DATE = re.compile(r"\s+ON\s+\d{1,2}-\d{1,2}\b")
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


def normalise_series(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Messy bank text -> (normalised merchant text, is_refund flag)."""
    s = raw.fillna("").astype(str).str.upper().str.strip()
    is_refund = s.str.contains(_REFUND)
    s = s.str.replace(_REFUND, "", regex=True)
    s = s.str.replace(_PREFIX, "", regex=True)
    s = s.str.replace(_REFUND, "", regex=True)          # "POS REFUND X" style, just in case
    s = s.str.replace(_DATE, "", regex=True)
    s = s.str.replace(_DIGITS, "", regex=True)
    s = s.str.replace(_SPACES, " ", regex=True).str.strip()
    return s, is_refund


def normalise(text: str) -> str:
    return normalise_series(pd.Series([text]))[0].iloc[0]


# =============================================================================
# 2. Keyword baseline (ordered; first match wins; default Other)
#    Written from category_boundaries.md + general UK brand knowledge.
#    Not tuned on validation results.
# =============================================================================
KEYWORD_RULES: list[tuple[str, str]] = [
    ("Automotive",       r"DART CHARGE"),                                     # rule 6
    ("Home Improvement", r"BRITISH GAS SERVICES|HOMESERVE"),                  # rule 10
    ("Electricity",      r"PULSE|RECHARGE|POD POINT|IONITY|GRIDSERVE|INSTAVOLT|"
                         r"SUPERCHARGER|CHARGING|CHARGEPOINT"),               # rule 3
    ("Electricity",      r"\bELEC\b|ELECTRICITY"),                            # rule 7
    ("Gas",              r"GAS SUPPLY"),                                      # rule 8
    ("Utilities",        r"DUAL FUEL|ENERGY|BRITISH GAS|\bPOWER\b|\bE\.?ON\b"),  # rule 9
    ("Fuel",             r"\bPFS\b|PETROL|\bFUEL\b|\bSHELL\b|\bBP\b|ESSO|TEXACO|"
                         r"\bJET\b|\bGULF\b|\bMFG\b|SERVICE STATION|FORECOURT"),  # rules 1, 4
    ("Automotive",       r"MOTOR|TYRE|KWIK FIT|HALFORDS|\bMOT\b|PARKING|CAR PARK|\bNCP\b|"
                         r"RINGGO|CAR WASH|\bAA\b|\bRAC\b|DVLA|VEHICLE|BLACK HORSE|"
                         r"CAR FINANCE|\bTOLL\b|GARAGE|ADMIRAL"),             # rule 5
    ("Public Transport", r"RAIL|TRAIN|\bTFL\b|\bBUS\b|COACH|STAGECOACH|ARRIVA|\bLNER\b|"
                         r"AVANTI|\bGWR\b|TRANSPORT FOR|NATIONAL EXPRESS|LIME\*|"
                         r"CYCLES|\bTRAM\b|METRO"),                           # rule 13
    ("Home Improvement", r"B&Q|WICKES|SCREWFIX|TOOLSTATION|HOMEBASE|TRAVIS PERKINS|JEWSON|"
                         r"CHECKATRADE|ROOFING|GLAZING|INSULATION|PLUMBING|HEATING|"
                         r"BUILDERS|\bDIY\b"),                                # rule 15
    ("Utilities",        r"WATER|SEVERN TRENT|UNITED UTILITIES|\bBT\b|\bSKY\b|VIRGIN MEDIA|"
                         r"VODAFONE|\bEE\b|TALKTALK|BROADBAND|TELECOM|TV LICENCE"),  # rule 11
]


def keyword_predict(norm: pd.Series) -> np.ndarray:
    out = np.full(len(norm), "Other", dtype=object)
    done = np.zeros(len(norm), dtype=bool)
    for cat, pattern in KEYWORD_RULES:
        hit = norm.str.contains(pattern, regex=True).to_numpy() & ~done
        out[hit] = cat
        done |= hit
    return out


# =============================================================================
# 3. Model
# =============================================================================
def make_model(c: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                  sublinear_tf=True, lowercase=False)),
        ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=2000)),
    ])


def tune_c(x: pd.Series, y: pd.Series, w: np.ndarray, grid=(0.1, 0.3, 1.0, 3.0, 10.0)) -> tuple[float, dict]:
    """5-fold stratified CV on TRAIN unique strings, scored by count-weighted macro-F1."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    scores = {}
    for c in grid:
        fold = []
        for tr, te in skf.split(x, y):
            m = make_model(c).fit(x.iloc[tr], y.iloc[tr], clf__sample_weight=w[tr])
            fold.append(f1_score(y.iloc[te], m.predict(x.iloc[te]), average="macro",
                                 sample_weight=w[te], labels=CATS, zero_division=0))
        scores[c] = float(np.mean(fold))
    best = max(scores, key=lambda k: (scores[k], -k))   # tie -> smaller C (simpler)
    return best, scores


# =============================================================================
# 4. Data
# =============================================================================
def load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (rows, uniq).

    rows: one per transaction -> transaction_id, split, category, norm_id
    uniq: one per normalised string -> norm (index = norm_id)
    """
    tx = pd.read_csv(data_dir / "transactions.csv",
                     usecols=["transaction_id", "customer_id", "date", "merchant_description"])
    assert pd.to_datetime(tx["date"]).max().date() <= C.CUTOFF_DATE, "transaction after cutoff"
    labels = pd.read_csv(data_dir / "labels_transaction_category.csv")
    splits = pd.read_csv(data_dir / "splits.csv")

    raw_codes, raw_uniques = pd.factorize(tx["merchant_description"])
    norm_raw, _ = normalise_series(pd.Series(raw_uniques))
    norm_codes, norm_uniques = pd.factorize(norm_raw)
    rows = pd.DataFrame({
        "transaction_id": tx["transaction_id"].to_numpy(),
        "customer_id": tx["customer_id"].to_numpy(),
        "norm_id": norm_codes[raw_codes],
    })
    rows = rows.merge(labels, on="transaction_id", how="left").merge(splits, on="customer_id", how="left")
    assert rows["split"].notna().all(), "customer missing from splits.csv"
    uniq = pd.DataFrame({"norm": norm_uniques})
    return rows.drop(columns="customer_id"), uniq


def counts_by(rows: pd.DataFrame, uniq: pd.DataFrame, split_mask) -> pd.DataFrame:
    """(norm_id, category) -> count for the selected rows."""
    g = rows.loc[split_mask].groupby(["norm_id", "category"]).size().rename("n").reset_index()
    g["norm"] = uniq["norm"].to_numpy()[g["norm_id"]]
    return g


# =============================================================================
# 5. Evaluation helpers
# =============================================================================
def metrics(y, p, w=None) -> dict:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=CATS, sample_weight=w, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, p, sample_weight=w)),
        "macro_f1": float(f1_score(y, p, labels=CATS, average="macro", sample_weight=w, zero_division=0)),
        "per_class": {c: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                          "support": float(sup[i])} for i, c in enumerate(CATS)},
    }


def plot_confusion(y, p, w, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, p, labels=CATS, sample_weight=w)
    row = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CATS)), CATS, rotation=45, ha="right")
    ax.set_yticks(range(len(CATS)), CATS)
    for i in range(len(CATS)):
        for j in range(len(CATS)):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.3f}\n({int(cm[i, j]):,})", ha="center", va="center",
                        fontsize=7, color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return cm


def cm_to_md(cm) -> str:
    short = [c.replace("Public Transport", "PubTrans").replace("Home Improvement", "HomeImp") for c in CATS]
    lines = ["| true \\ pred | " + " | ".join(short) + " |", "|---" * (len(CATS) + 1) + "|"]
    for i, c in enumerate(short):
        lines.append(f"| {c} | " + " | ".join(f"{int(v):,}" for v in cm[i]) + " |")
    return "\n".join(lines)


TRICKY = [
    ("CONTACTLESS BP 4471 LEEDS", "Fuel"),
    ("BP PULSE 0021", "Electricity"),
    ("POS SHELL 1182 ON 03-02", "Fuel"),
    ("SHELL RECHARGE", "Electricity"),
    ("CARD PAYMENT TO TESCO PFS 2231 YORK", "Fuel"),
    ("CARD PAYMENT TO TESCO STORES 2231 YORK", "Other"),
    ("DD DART CHARGE 88123456", "Automotive"),
    ("DD BRITISH GAS 1234567", "Utilities"),
    ("DD BRITISH GAS SERVICES", "Home Improvement"),
    ("DD BRITISH GAS GAS SUPPLY", "Gas"),
    ("DIRECT DEBIT OCTOPUS ENERGY", "Utilities"),
    ("DIRECT DEBIT OCTOPUS ENERGY ELEC", "Electricity"),
    ("DD EDF ENERGY DUAL FUEL", "Utilities"),
    ("SANTANDER CYCLES", "Public Transport"),
    ("CONTACTLESS UBER *TRIP 6783", "Other"),
    ("UBER EATS", "Other"),
    ("CARD PAYMENT TO EXETER INSULATION LTD", "Home Improvement"),
    ("DD LEEDS COUNCIL TAX", "Other"),
    ("REFUND TESCO PFS", "Fuel"),
    ("Contactless Bp Pulse 221 London", "Electricity"),
]

# Brands removed entirely from training for the leave-merchant-out test.
# Chosen so every category loses at least one brand; OVO covers Electricity,
# Gas and Utilities (ELEC / GAS SUPPLY / DUAL FUEL) at once.
HOLDOUT_BRANDS = ["ESSO", "ASDA PETROL", "IONITY", "GRIDSERVE", "OVO ENERGY", "ANGLIAN WATER",
                  "TALKTALK", "SCOTRAIL", "ARRIVA", "SCREWFIX", "INSULATION LTD", "KWIK FIT",
                  "AVIVA MOTOR", "ALDI", "GREGGS", "BOLT.EU"]


def predict_table(model, raw: list[str]) -> pd.DataFrame:
    norm, _ = normalise_series(pd.Series(raw))
    proba = model.predict_proba(norm)
    return pd.DataFrame({
        "normalised": norm,
        "baseline": keyword_predict(norm),
        "model": model.classes_[proba.argmax(1)],
        "model_conf": proba.max(1),
    })


# =============================================================================
# 6. Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    ap.add_argument("--no-pred-file", action="store_true", help="skip writing the 4.4M-row prediction CSV")
    args = ap.parse_args()
    t0 = time.time()
    for d in (ARTIFACTS, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rows, uniq = load(args.data)
    is_train, is_val = rows["split"].eq("train"), rows["split"].eq("val")
    print(f"Loaded {len(rows):,} transactions -> {len(uniq):,} unique normalised strings "
          f"({time.time() - t0:.0f}s)")

    # --- sanity: normalisation must never merge two categories ---
    per_norm = rows.groupby("norm_id")["category"].nunique()
    clashes = uniq.loc[per_norm[per_norm > 1].index, "norm"].tolist()
    assert not clashes, f"normalisation merged categories: {clashes[:10]}"

    # --- train set: unique strings of TRAIN customers, weighted by count ---
    tr = counts_by(rows, uniq, is_train)
    w_tr = tr["n"].to_numpy(dtype=float)
    best_c, cv_scores = tune_c(tr["norm"], tr["category"], w_tr)
    model = make_model(best_c).fit(tr["norm"], tr["category"], clf__sample_weight=w_tr)
    print(f"C chosen by 5-fold CV on train: {best_c} (CV macro-F1 {cv_scores})")

    # --- predict every unique string once ---
    proba = model.predict_proba(uniq["norm"])
    uniq["model"] = model.classes_[proba.argmax(1)]
    uniq["model_conf"] = proba.max(1)
    uniq["baseline"] = keyword_predict(uniq["norm"])

    # --- validation (VAL customers) ---
    va = counts_by(rows, uniq, is_val)
    va = va.join(uniq[["model", "baseline"]], on="norm_id")
    seen = set(tr["norm"])
    va["seen_in_train"] = va["norm"].isin(seen)
    res = {}
    for name in ("baseline", "model"):
        res[name] = {
            "rows": metrics(va["category"], va[name], va["n"].to_numpy(float)),
            "unique_strings": metrics(va["category"], va[name]),
        }
        unseen = va[~va["seen_in_train"]]
        res[name]["unique_strings_not_in_train"] = (
            metrics(unseen["category"], unseen[name]) if len(unseen) else None)
    cms = {name: plot_confusion(va["category"], va[name], va["n"].to_numpy(float),
                                f"{name.title()} - val transactions (row-normalised)",
                                FIG_DIR / f"txn_confusion_{name}.png")
           for name in ("baseline", "model")}

    # --- errors on val (unique strings) ---
    errors = va[va["model"] != va["category"]].sort_values("n", ascending=False)

    # --- tricky pairs + unseen merchants ---
    tricky = predict_table(model, [t for t, _ in TRICKY])
    tricky.insert(0, "description", [t for t, _ in TRICKY])
    tricky.insert(1, "expected", [e for _, e in TRICKY])
    unseen_df = pd.read_csv(UNSEEN_CSV)
    up = predict_table(model, unseen_df["description"].tolist())
    unseen_df = pd.concat([unseen_df, up], axis=1)
    leaked = unseen_df[unseen_df["normalised"].isin(set(uniq["norm"]))]["description"].tolist()
    unseen_res = {name: metrics(unseen_df["expected_category"], unseen_df[name]) for name in ("baseline", "model")}

    # --- leave-merchant-out: retrain without held-out brands, test on them ---
    pat = "|".join(re.escape(b) for b in HOLDOUT_BRANDS)
    lmo_model = make_model(best_c)
    tr_keep = ~tr["norm"].str.contains(pat)
    lmo_model.fit(tr.loc[tr_keep, "norm"], tr.loc[tr_keep, "category"],
                  clf__sample_weight=w_tr[tr_keep.to_numpy()])
    lmo = va[va["norm"].str.contains(pat)].copy()
    lmo["brand"] = lmo["norm"].str.extract(f"({pat})", expand=False)
    lmo["lmo_model"] = lmo_model.predict(lmo["norm"])
    lmo_res = {
        "model": metrics(lmo["category"], lmo["lmo_model"]),
        "baseline": metrics(lmo["category"], lmo["baseline"]),
    }
    lmo_brand = (lmo.assign(ok=lmo["lmo_model"].eq(lmo["category"]))
                 .groupby(["brand", "category"])["ok"].agg(["mean", "size"]).reset_index())

    # --- save model + predictions ---
    joblib.dump({"pipeline": model, "normalise_version": NORMALISE_VERSION, "C": best_c,
                 "classes": list(model.classes_), "trained_on": "train-split customers",
                 "n_train_transactions": int(is_train.sum()),
                 "data_dir": str(args.data)}, ARTIFACTS / "txn_classifier.joblib")
    if not args.no_pred_file:
        out = pd.DataFrame({
            "transaction_id": rows["transaction_id"],
            "predicted_category": uniq["model"].to_numpy()[rows["norm_id"]],
            "category_confidence": np.round(uniq["model_conf"].to_numpy()[rows["norm_id"]], 4),
        })
        out.to_csv(ARTIFACTS / "txn_categories_pred.csv", index=False)

    # --- report ---
    summary = {
        "data_dir": str(args.data), "n_transactions": int(len(rows)),
        "n_unique_normalised": int(len(uniq)), "n_train_unique": int(len(tr)),
        "n_val_unique": int(len(va)), "n_val_unique_not_in_train": int((~va["seen_in_train"]).sum()),
        "best_C": best_c, "cv_macro_f1": cv_scores, "val": res, "unseen_merchants": unseen_res,
        "leave_merchant_out": lmo_res, "unseen_strings_present_in_data": leaked,
    }
    (REPORT_DIR / "txn_classifier_metrics.json").write_text(json.dumps(summary, indent=2))
    write_report(summary, res, cms, tricky, unseen_df, lmo_brand, lmo_res, errors, args)

    # --- plain-English summary ---
    b, m = res["baseline"]["rows"], res["model"]["rows"]
    print("\n=== Transaction categoriser: summary ===")
    print(f"Val transactions: model macro-F1 {m['macro_f1']:.4f} (acc {m['accuracy']:.4f}) vs "
          f"keyword baseline {b['macro_f1']:.4f} (acc {b['accuracy']:.4f}).")
    print(f"Val unique strings: model {res['model']['unique_strings']['macro_f1']:.4f} vs "
          f"baseline {res['baseline']['unique_strings']['macro_f1']:.4f}.")
    print(f"Unseen hand-written merchants ({len(unseen_df)}): model accuracy "
          f"{unseen_res['model']['accuracy']:.2f} vs baseline {unseen_res['baseline']['accuracy']:.2f}.")
    print(f"Leave-merchant-out ({len(lmo)} strings, {len(HOLDOUT_BRANDS)} brands never seen in training): "
          f"model accuracy {lmo_res['model']['accuracy']:.2f}, macro-F1 {lmo_res['model']['macro_f1']:.2f}.")
    print(f"Tricky pairs: model got {int((tricky['model'] == tricky['expected']).sum())}/{len(tricky)}, "
          f"baseline {int((tricky['baseline'] == tricky['expected']).sum())}/{len(tricky)}.")
    if leaked:
        print(f"WARNING: unseen-merchant strings found in data: {leaked}")
    print(f"Wrote artifacts/txn_classifier.joblib, artifacts/txn_categories_pred.csv, "
          f"reports/ml/txn_classifier.md ({time.time() - t0:.0f}s total).")


def write_report(summary, res, cms, tricky, unseen_df, lmo_brand, lmo_res, errors, args):
    def row(name, scope):
        m = res[name][scope]
        return f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} |" if m else f"| {name} | - | - |"

    def per_class(name):
        pc = res[name]["rows"]["per_class"]
        lines = ["| category | precision | recall | F1 | val rows |", "|---|---|---|---|---|"]
        lines += [f"| {c} | {pc[c]['precision']:.4f} | {pc[c]['recall']:.4f} | {pc[c]['f1']:.4f} | "
                  f"{int(pc[c]['support']):,} |" for c in CATS]
        return "\n".join(lines)

    def mdtable(df, cols, fmt=None):
        fmt = fmt or {}
        lines = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    tick = lambda ok: "OK" if ok else "**WRONG**"  # noqa: E731
    tricky = tricky.assign(model_ok=[tick(a == b) for a, b in zip(tricky["model"], tricky["expected"])],
                           base_ok=[tick(a == b) for a, b in zip(tricky["baseline"], tricky["expected"])])
    unseen_df = unseen_df.assign(model_ok=[tick(a == b) for a, b in zip(unseen_df["model"], unseen_df["expected_category"])],
                                 base_ok=[tick(a == b) for a, b in zip(unseen_df["baseline"], unseen_df["expected_category"])])
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    s = summary
    md = f"""# Transaction categoriser (FR2) - evaluation

Generated by `python -m models.txn_classifier --data {args.data}`. Seed {C.SEED}.

## Setup
- **Task:** one of {len(CATS)} categories per transaction, decided from the merchant text alone
  (rules: `data/reference/category_boundaries.md`).
- **Split:** model trained on transactions of **train customers** only; all numbers below are on
  **val customers** (customer-level split from `splits.csv`). Test customers are not used here.
- **Normalisation (v{NORMALISE_VERSION}):** uppercase; strip `REFUND` (kept as a flag) and one channel prefix
  (`CARD PAYMENT TO`, `DIRECT DEBIT`, `CONTACTLESS`, `DDR`, `DD`, `POS`, `VIS`); remove ` ON dd-mm`;
  remove digits; collapse spaces. Town names are kept.
  {s['n_transactions']:,} transactions -> {s['n_unique_normalised']:,} unique normalised strings
  (checked: no normalised string carries more than one category).
- **Baseline:** {len(KEYWORD_RULES)} ordered keyword rules written from the boundary document and general UK
  brand knowledge, not tuned on validation.
- **Model:** TF-IDF character n-grams (`char_wb`, 2-5, min_df 2, sublinear tf) + logistic regression
  (class_weight balanced). Trained on {s['n_train_unique']:,} unique train strings with
  sample_weight = count. C = {s['best_C']} chosen by 5-fold stratified CV on train
  (count-weighted macro-F1: {", ".join(f"C={k}: {v:.4f}" for k, v in s['cv_macro_f1'].items())}).

## Results on validation customers

**All val transactions (row-weighted)**

| model | accuracy | macro-F1 |
|---|---|---|
{row("baseline", "rows")}
{row("model", "rows")}

**Unique val strings (each string counts once, {s['n_val_unique']:,} strings)**

| model | accuracy | macro-F1 |
|---|---|---|
{row("baseline", "unique_strings")}
{row("model", "unique_strings")}

**Val strings never seen in train ({s['n_val_unique_not_in_train']:,} strings)**

| model | accuracy | macro-F1 |
|---|---|---|
{row("baseline", "unique_strings_not_in_train")}
{row("model", "unique_strings_not_in_train")}

### Per-class (model, val transactions)
{per_class("model")}

### Per-class (keyword baseline, val transactions)
{per_class("baseline")}

### Confusion matrix (model, val transactions, counts)
{cm_to_md(cms["model"])}

Figures: `figures/txn_confusion_model.png`, `figures/txn_confusion_baseline.png`.

### Largest model errors on val (unique strings)
{mdtable(errors.head(15), ["norm", "category", "model", "n"]) if len(errors) else "None."}

## Tricky boundary cases
{mdtable(tricky, ["description", "expected", "model", "model_conf", "model_ok", "baseline", "base_ok"], {"model_conf": f3})}

## Generalisation 1: hand-written unseen merchants (`models/unseen_merchants.csv`)
{len(unseen_df)} strings for merchants that do not appear in the generator, labelled by the boundary rules.
Model accuracy **{s['unseen_merchants']['model']['accuracy']:.2f}** (macro-F1 {s['unseen_merchants']['model']['macro_f1']:.2f});
keyword baseline accuracy **{s['unseen_merchants']['baseline']['accuracy']:.2f}** (macro-F1 {s['unseen_merchants']['baseline']['macro_f1']:.2f}).

{mdtable(unseen_df, ["description", "expected_category", "model", "model_conf", "model_ok", "baseline", "base_ok", "note"], {"model_conf": f3})}

## Generalisation 2: leave-merchant-out
The model is retrained with every training string containing one of these brands removed:
{", ".join(f"`{b}`" for b in HOLDOUT_BRANDS)}. It is then scored on the val strings of those brands, which it has never seen.
Model accuracy **{lmo_res['model']['accuracy']:.3f}**, macro-F1 **{lmo_res['model']['macro_f1']:.3f}**.
(The keyword baseline scores {lmo_res['baseline']['accuracy']:.3f} here, but that is not a fair comparison:
its rules were written by someone who already knew these brand names.)

{mdtable(lmo_brand, ["brand", "category", "mean", "size"], {"mean": f3})}

## Honest reading of these results
- The synthetic generator draws merchants from a **closed list**, and train and val customers share it.
  In-distribution accuracy is therefore close to perfect for both methods and says little about real-world
  performance. The meaningful evidence is the two generalisation tests above.
- **Hybrid (keyword fallback for low-confidence predictions): considered but not built.** On our data every
  downstream feature and score is identical with the plain model, so we prioritised integration. It would mainly
  help with brand-new merchants (unseen-merchant accuracy about 0.5 for both the model and the keyword rules),
  which we report as a limitation.
- Real bank text is messier (truncation, merchant acquirer codes, foreign merchants). Before production use
  we would need labelled real descriptions and periodic re-labelling; low `category_confidence` rows should
  be routed to the keyword rules or human review.
- Category is decided from text alone by design (boundary document), so amount and customer context are
  deliberately not used.

## Outputs
- `artifacts/txn_classifier.joblib` - vectoriser + model + normaliser version
- `artifacts/txn_categories_pred.csv` - transaction_id, predicted_category, category_confidence (max class probability)
- `reports/ml/txn_classifier_metrics.json` - all numbers above
"""
    (REPORT_DIR / "txn_classifier.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
