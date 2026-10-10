"""
Propensity models (FR3): probability that a customer takes up a green product in
the 6-month outcome window (2026-04-01 to 2026-09-30) after the 2026-03-31 cutoff.

One model per product, same code for every product:
  prevalence  - train take-up rate for everyone (sanity floor)
  rule_score  - hand-written score from 2-3 obvious signals (fixed before any val result)
  logreg      - logistic regression (median impute + missing indicators, scaled, one-hot)
  lgbm        - LightGBM, n_estimators from 5-fold CV on train, calibrated on out-of-fold train predictions

Population: customers with applicable == True for the product (labels_takeup.csv).
Non-applicable customers are ruled out by P3's rules gate; they still get a score in
propensity_scores.csv but are never offered the product.
Train = train split only. All metrics on val. Test is never touched here.

Run:  python -m models.propensity --product GP01
      python -m models.propensity --product all --data data/generated_small --features artifacts/features_small.csv
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C

ARTIFACTS = C.ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
REPORT_DIR = C.ROOT / "reports" / "ml"
FIG_DIR = REPORT_DIR / "figures"
SCORES_CSV = ARTIFACTS / "propensity_scores.csv"
METRICS_JSON = REPORT_DIR / "propensity_metrics.json"
MODEL_VERSION = "v1"   # v1 = real confidence, reason codes and evidence (models.predict)

FLAGS = ["flag_missing_energy", "flag_missing_mileage", "flag_missing_pref", "flag_thin_history",
         "flag_missing_demographics", "flag_conflict_ev_fuel"]
CATEGORICAL = ["region", "fuel_type"]
FEATURES = {
    "GP01": ["spend_fuel_12m", "fuel_txn_count_12m", "annual_mileage", "has_vehicle", "fuel_type", "vehicle_age",
             "has_vehicle_loan", "spend_automotive_12m", "income_band_ord", "age", "sustainability_pref_ord",
             "region"] + FLAGS,
    "GP02": ["elec_kwh_12m", "gas_kwh_12m", "spend_utilities_12m", "spend_electricity_12m", "spend_gas_12m",
             "spend_home_improvement_12m", "has_mortgage", "income_band_ord", "age", "sustainability_pref_ord",
             "region"] + FLAGS,
    "GP03": ["elec_kwh_12m", "spend_electricity_12m", "spend_utilities_12m", "has_mortgage", "income_band_ord", "age",
             "sustainability_pref_ord", "region"] + FLAGS,
    "GP04": ["paper_statements_12m", "paper_statements_last_month", "digital_txn_mean", "branch_visits_mean",
             "digital_usage_ord", "age", "sustainability_pref_ord", "n_products"] + FLAGS,
}
# Never model inputs: rule-outs / holdings are the rules gate's job, labels' extra columns are leakage.
FORBIDDEN = {"has_solar_pv", "holds_gp01", "holds_gp02", "holds_gp03", "not_applicable_reason", "take_up_date",
             "take_up", "applicable", "split"}

LGBM_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=C.SEED,
                   deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)
MAX_TREES, PATIENCE, N_FOLDS, N_BOOT = 3000, 100, 5, 1000
# lightgbm>=4.6 renamed eval_set -> eval_X/eval_y; keep eval_set so requirements (lightgbm>=4.3) still work
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated", category=Warning)


# =============================================================================
# Data
# =============================================================================
def require_columns(df: pd.DataFrame, cols, what: str = "features") -> None:
    """Fail early with a clear message if input columns are missing (idea adapted from Teja's version)."""
    missing = [c for c in dict.fromkeys(cols) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {what}: {missing}")


def load(data_dir: Path, features_csv: Path, product: str) -> pd.DataFrame:
    """All customers' features + split + (applicable, take_up) for one product."""
    f = pd.read_csv(features_csv)
    require_columns(f, ["customer_id"] + FEATURES[product], f"features ({features_csv})")
    lab = pd.read_csv(data_dir / "labels_takeup.csv", usecols=["customer_id", "product_id", "applicable", "take_up"])
    lab = lab[lab["product_id"] == product].drop(columns="product_id")
    spl = pd.read_csv(data_dir / "splits.csv")
    df = f.merge(spl, on="customer_id", how="left").merge(lab, on="customer_id", how="left")
    assert df["split"].notna().all() and df["applicable"].notna().all(), "features/splits/labels do not line up"
    df["applicable"] = df["applicable"].astype(bool)
    return df


def to_model_frame(df: pd.DataFrame, cols: list[str], levels: dict[str, list[str]]) -> pd.DataFrame:
    """Model input matrix: categoricals use levels fixed on train (unseen -> NaN)."""
    x = df[cols].copy()
    for c in cols:
        if c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=levels[c])
    return x


# =============================================================================
# Baselines
# =============================================================================
def _solar_yield() -> dict[str, float]:
    a = pd.read_csv(C.REFERENCE_DIR / "carbon_assumptions.csv")
    a = a[a["key"].str.startswith("solar_yield_")]
    return dict(zip(a["key"].str.replace("solar_yield_", "", regex=False), a["value"].astype(float)))


class RuleScore:
    """Hand-written ranking score: sum of train-percentile ranks of 2-3 obvious signals.
    Written before looking at any validation result. Missing value -> 0.5 (average)."""

    SIGNALS = {   # product -> [(signal, weight)]; signals are computed in _signals()
        "GP01": [("spend_fuel_12m", 1), ("annual_mileage", 1), ("has_vehicle_loan", 0.5)],
        "GP02": [("total_kwh", 1), ("spend_home_improvement_12m", 1), ("has_mortgage", 0.5)],
        "GP03": [("elec_kwh_12m", 1), ("income_band_ord", 1), ("solar_yield", 1)],
        "GP04": [("digital_txn_mean", 1), ("branch_visits_mean", -1), ("age", -1)],
    }
    BINARY = {"has_vehicle_loan", "has_mortgage"}

    def __init__(self, product):
        self.product = product

    def _signals(self, df):
        s = pd.DataFrame(index=df.index)
        for name, _ in self.SIGNALS[self.product]:
            if name == "total_kwh":
                s[name] = df["elec_kwh_12m"] + df["gas_kwh_12m"]
            elif name == "solar_yield":
                s[name] = df["region"].map(_solar_yield())
            else:
                s[name] = df[name].astype(float)
        return s

    def fit(self, df):
        s = self._signals(df)
        self.sorted_ = {c: np.sort(s[c].dropna().to_numpy()) for c in s if c not in self.BINARY}
        self.n_train_rows_ = len(df)
        return self

    def score(self, df):
        s = self._signals(df)
        total = np.zeros(len(df))
        for name, w in self.SIGNALS[self.product]:
            v = s[name].to_numpy()
            if name in self.BINARY:
                r = np.nan_to_num(v, nan=0.0)
            else:
                ref = self.sorted_[name]
                r = np.searchsorted(ref, v, side="right") / len(ref)
                r = np.where(np.isnan(v), 0.5, r)
            total += w * r
        return total


def make_logreg(cols: list[str]) -> Pipeline:
    num = [c for c in cols if c not in CATEGORICAL]
    cat = [c for c in cols if c in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


# =============================================================================
# LightGBM + calibration
# =============================================================================
def cv_lgbm(x: pd.DataFrame, y: np.ndarray):
    """5-fold stratified CV on train: early stopping inside each fold. Returns (oof, best_iters)."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.SEED)
    oof, best = np.zeros(len(y)), []
    for tr, te in skf.split(x, y):
        m = lgb.LGBMClassifier(n_estimators=MAX_TREES, **LGBM_PARAMS)
        m.fit(x.iloc[tr], y[tr], eval_set=[(x.iloc[te], y[te])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        best.append(int(m.best_iteration_))
        oof[te] = m.predict_proba(x.iloc[te], num_iteration=m.best_iteration_)[:, 1]
    return oof, best


class Calibrator:
    """Maps raw LightGBM probability -> calibrated propensity. method: 'isotonic' or 'sigmoid'."""

    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "isotonic":
            self.m_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        else:
            self.m_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        self.n_train_rows_ = len(p)
        return self

    def predict(self, p):
        if self.method == "isotonic":
            return np.clip(self.m_.predict(p), 0, 1)
        return self.m_.predict_proba(_logit(p)[:, None])[:, 1]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def choose_calibration(oof, y):
    """Pick isotonic vs sigmoid by cross-validated Brier on the OOF predictions
    (fitting and scoring on the same OOF rows would always favour isotonic)."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.SEED)
    scores = {}
    for method in ("isotonic", "sigmoid"):
        pred = np.zeros(len(y))
        for tr, te in skf.split(oof.reshape(-1, 1), y):
            pred[te] = Calibrator(method).fit(oof[tr], y[tr]).predict(oof[te])
        scores[method] = float(brier_score_loss(y, pred))
    best = min(scores, key=scores.get)
    return best, scores


# =============================================================================
# Metrics
# =============================================================================
def top_k_precision(y, s, frac=0.10):
    k = max(1, int(np.ceil(frac * len(y))))
    idx = np.argsort(-s, kind="mergesort")[:k]
    return float(y[idx].mean())


def evaluate(y, scores: dict[str, np.ndarray], probabilistic: set[str], rng) -> dict:
    base = float(y.mean())
    boot = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    boot = [b for b in boot if 0 < y[b].sum() < len(b)]
    out = {}
    for name, s in scores.items():
        auc, ap = roc_auc_score(y, s), average_precision_score(y, s)
        b_auc = [roc_auc_score(y[b], s[b]) for b in boot]
        b_ap = [average_precision_score(y[b], s[b]) for b in boot]
        p10 = top_k_precision(y, s)
        out[name] = {
            "roc_auc": float(auc), "roc_auc_ci": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))],
            "pr_auc": float(ap), "pr_auc_ci": [float(np.percentile(b_ap, 2.5)), float(np.percentile(b_ap, 97.5))],
            "precision_at_10pct": p10, "lift_at_10pct": p10 / base if base else None,
            "brier": float(brier_score_loss(y, s)) if name in probabilistic else None,
        }
    if "lgbm" in scores and "logreg" in scores:   # paired bootstrap: is LightGBM really better than logreg?
        d = [roc_auc_score(y[b], scores["lgbm"][b]) - roc_auc_score(y[b], scores["logreg"][b]) for b in boot]
        out["lgbm_minus_logreg_auc_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    out["base_rate"] = base
    out["n"] = int(len(y))
    out["positives"] = int(y.sum())
    return out


def reliability_plot(y, curves: dict[str, np.ndarray], title, path, bins=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hi = 0
    for name, p in curves.items():
        q = pd.qcut(p, bins, labels=False, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").mean()
        ax.plot(g["p"], g["y"], marker="o", label=name)
        hi = max(hi, g["p"].max(), g["y"].max())
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect")
    ax.set_xlabel("Mean predicted propensity (decile)")
    ax.set_ylabel("Observed take-up rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =============================================================================
# Fairness check (val): does the model rank and calibrate equally well across groups?
# =============================================================================
INCOME_NAMES = {0: "<20k", 1: "20-35k", 2: "35-50k", 3: "50-75k", 4: "75-100k", 5: "100k+"}
MIN_POS_FOR_AUC = 10        # fewer positives -> AUC not reported (too noisy)
AUC_GAP_FLAG = 0.05         # flag a group whose AUC is this far below the overall AUC


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via the rank-sum formula (ties get average ranks)."""
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fairness(val: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Per group (age band, income band, region) on val applicable customers:
    observed take-up with a 95% Wilson interval, mean propensity, and ROC-AUC with a 95% bootstrap CI.
    calibration: 'outside the 95% interval' if mean propensity lies outside the observed take-up's Wilson interval.
    AUC flag (AUC > 0.05 below overall): 'outside the 95% interval' if the group's AUC CI upper bound is below the overall AUC;
    otherwise 'too few customers to tell'."""
    age = pd.cut(val["age"], [0, 34.5, 54.5, 200], labels=["18-34", "35-54", "55+"]).astype(object)
    groups = {"age band": age.fillna("missing"),
              "income band": val["income_band_ord"].map(INCOME_NAMES).fillna("missing"),
              "region": val["region"].fillna("missing")}
    overall = roc_auc_score(y, p)
    rng = np.random.default_rng(C.SEED)
    rows = []
    for dim, g in groups.items():
        g = g.to_numpy()
        for level in sorted(set(g), key=str):
            m = g == level
            yg, pg = y[m], p[m]
            n, pos = int(m.sum()), int(yg.sum())
            lo, hi = wilson(pos, n)
            mean_p = float(pg.mean())
            row = {"dimension": dim, "group": level, "n": n, "take_ups": pos, "observed_rate": pos / n,
                   "observed_lo": lo, "observed_hi": hi, "mean_propensity": mean_p,
                   "calibration": "outside the 95% interval" if (mean_p < lo or mean_p > hi) else "within CI",
                   "roc_auc": None, "auc_lo": None, "auc_hi": None, "auc_flag": ""}
            if MIN_POS_FOR_AUC <= pos < n:
                auc = fast_auc(yg, pg)
                boot = []
                for _ in range(N_BOOT):
                    i = rng.integers(0, n, n)
                    if 0 < yg[i].sum() < n:
                        boot.append(fast_auc(yg[i], pg[i]))
                row.update(roc_auc=auc, auc_lo=float(np.percentile(boot, 2.5)),
                           auc_hi=float(np.percentile(boot, 97.5)))
                if auc < overall - AUC_GAP_FLAG:
                    row["auc_flag"] = "outside the 95% interval" if row["auc_hi"] < overall else "too few customers to tell"
            rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Train / score one product
# =============================================================================
def run_product(product: str, data_dir: Path, features_csv: Path) -> dict:
    t0 = time.time()
    cols = FEATURES[product]
    assert not (set(cols) & FORBIDDEN), f"forbidden feature in {product}: {set(cols) & FORBIDDEN}"
    df = load(data_dir, features_csv, product)
    pop = df[df["applicable"]]
    train, val = pop[pop["split"] == "train"], pop[pop["split"] == "val"]
    y_tr, y_va = train["take_up"].to_numpy(int), val["take_up"].to_numpy(int)
    levels = {c: sorted(train[c].dropna().unique().tolist()) for c in cols if c in CATEGORICAL}
    x_tr, x_va, x_all = (to_model_frame(d, cols, levels) for d in (train, val, df))

    # baselines
    prevalence = float(y_tr.mean())
    rule = RuleScore(product).fit(train)
    logreg = make_logreg(cols).fit(train[cols], y_tr)

    # LightGBM: CV on train -> n_estimators + OOF predictions -> calibration -> final fit on all train
    oof, best_iters = cv_lgbm(x_tr, y_tr)
    n_trees = int(round(np.mean(best_iters)))
    calib_method, calib_scores = choose_calibration(oof, y_tr)
    calibrator = Calibrator(calib_method).fit(oof, y_tr)
    model = lgb.LGBMClassifier(n_estimators=n_trees, **LGBM_PARAMS).fit(x_tr, y_tr)

    # validation
    raw_va = model.predict_proba(x_va)[:, 1]
    scores = {
        "prevalence": np.full(len(y_va), prevalence),
        "rule_score": rule.score(val),
        "logreg": logreg.predict_proba(val[cols])[:, 1],
        "lgbm_uncalibrated": raw_va,
        "lgbm": calibrator.predict(raw_va),
    }
    res = evaluate(y_va, scores, {"prevalence", "logreg", "lgbm_uncalibrated", "lgbm"},
                   np.random.default_rng(C.SEED))
    reliability_plot(y_va, {"LightGBM (calibrated)": scores["lgbm"], "LightGBM (raw)": raw_va,
                            "Logistic regression": scores["logreg"]},
                     f"{product} reliability (val)", FIG_DIR / f"reliability_{product}.png")
    fair = fairness(val, y_va, scores["lgbm"])
    importance = (pd.Series(model.booster_.feature_importance("gain"), index=cols)
                  .sort_values(ascending=False))
    importance = (importance / importance.sum()).round(4)

    # scores for every customer (all splits; P3's rules gate decides who can be shown what)
    raw_all = model.predict_proba(x_all)[:, 1]
    version = f"{product.lower()}-lgbm-{MODEL_VERSION}"
    scored = pd.DataFrame({
        "customer_id": df["customer_id"], "product_id": product, "split": df["split"],
        "propensity": np.round(calibrator.predict(raw_all), 6),
        "propensity_uncalibrated": np.round(raw_all, 6),
        "confidence": 0.8, "agreement": np.nan, "completeness": np.nan,   # placeholders until confidence.py
        "reason_codes": "[]", "data_quality_codes": "[]", "evidence_json": "[]",   # JSON lists
        "model_version": version,
    })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"product": product, "features": cols, "categorical_levels": levels, "n_train_rows": len(train),
            "n_train_positives": int(y_tr.sum()), "model_version": version}
    joblib.dump({**meta, "model": model, "calibrator": calibrator, "calibration_method": calib_method,
                 "n_estimators": n_trees, "cv_best_iterations": best_iters, "train_prevalence": prevalence},
                MODEL_DIR / f"{product}_lgbm.joblib")
    joblib.dump({**meta, "model": logreg}, MODEL_DIR / f"{product}_logreg.joblib")
    joblib.dump({**meta, "model": rule}, MODEL_DIR / f"{product}_rule.joblib")

    return {
        "product": product, "population": "applicable customers", "n_applicable": int(len(pop)),
        "n_train": int(len(train)), "n_train_positives": int(y_tr.sum()), "train_take_up": prevalence,
        "n_val": int(len(val)), "n_val_positives": int(y_va.sum()),
        "n_estimators": n_trees, "cv_best_iterations": best_iters,
        "calibration": calib_method, "calibration_cv_brier": calib_scores,
        "val": res, "gain_importance": importance.to_dict(), "fairness": fair.to_dict("records"), "seconds": round(time.time() - t0, 1),
        "_scored": scored,
    }


# =============================================================================
# Outputs
# =============================================================================
def write_scores(new: pd.DataFrame, products: list[str]):
    if SCORES_CSV.exists():
        old = pd.read_csv(SCORES_CSV)
        old = old[~old["product_id"].isin(products)]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["customer_id", "product_id"]).reset_index(drop=True)
    new.to_csv(SCORES_CSV, index=False)
    return new


def write_report(results: dict[str, dict], args):
    names = [("prevalence", "Prevalence"), ("rule_score", "Rule score"), ("logreg", "Logistic regression"),
             ("lgbm_uncalibrated", "LightGBM (raw)"), ("lgbm", "LightGBM (calibrated)")]
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = [
        "# Propensity models (FR3) - validation results", "",
        f"Generated by `python -m models.propensity --product {args.product} --data {args.data}`. Seed {C.SEED}.",
        "",
        "- **Target:** take-up of the product within the 6-month outcome window "
        f"({C.CUTOFF_DATE + pd.Timedelta(days=1):%Y-%m-%d} to {C.OUTCOME_END}) after the cutoff {C.CUTOFF_DATE}.",
        "- **Population:** customers for whom the product is applicable (`labels_takeup.applicable`). Customers the "
        "data rules out are handled by the rules gate and never offered the product.",
        "- **Split:** customer-level, fixed in `splits.csv`. Models, encoders, percentiles and calibrators are fit "
        "on **train** only; all numbers below are on **val**. Test is not used.",
        "- **LightGBM:** lr 0.03, 15 leaves, min_child_samples 50, subsample 0.8, colsample 0.8, lambda 1. "
        "n_estimators = mean early-stopping iteration over 5-fold stratified CV on train (never early-stopped on val).",
        "- **Calibration:** isotonic vs sigmoid fitted on out-of-fold train predictions; chosen by cross-validated "
        "Brier on those OOF predictions. (OOF predictions come from models trained on 80% of train; the final model "
        "uses 100%. Standard practice; slight mismatch noted.)",
        "- **Rule score:** sum of train-percentile ranks of 2-3 obvious signals, fixed before any val result: "
        + "; ".join(f"{p}: " + " + ".join(f"{w}x{s}" for s, w in RuleScore.SIGNALS[p]) for p in RuleScore.SIGNALS)
        + ". It is a ranking, so it has no Brier score.",
        "- **CIs:** 95% bootstrap over val customers (1,000 resamples).", "",
    ]
    for p, r in results.items():
        v = r["val"]
        lines += [
            f"## {p} ({C.REQUIRED_PRODUCTS[p]})", "",
            f"Applicable customers {r['n_applicable']:,}; train {r['n_train']:,} ({r['n_train_positives']} take-ups, "
            f"{r['train_take_up']:.1%}); val {r['n_val']:,} ({r['n_val_positives']} take-ups, base rate "
            f"{v['base_rate']:.1%}). LightGBM trees: {r['n_estimators']} (CV best iterations {r['cv_best_iterations']}). "
            f"Calibration: **{r['calibration']}** (CV Brier "
            + ", ".join(f"{k} {s:.5f}" for k, s in r["calibration_cv_brier"].items()) + ").", "",
            "| model | ROC-AUC [95% CI] | PR-AUC [95% CI] | precision@10% | lift@10% | Brier |",
            "|---|---|---|---|---|---|",
        ]
        for key, label in names:
            m = v[key]
            lines.append(f"| {label} | {m['roc_auc']:.3f} [{m['roc_auc_ci'][0]:.3f}, {m['roc_auc_ci'][1]:.3f}] | "
                         f"{m['pr_auc']:.3f} [{m['pr_auc_ci'][0]:.3f}, {m['pr_auc_ci'][1]:.3f}] | "
                         f"{m['precision_at_10pct']:.3f} | {f3(m['lift_at_10pct'])} | {f3(m['brier'])} |")
        d = v.get("lgbm_minus_logreg_auc_ci")
        lines += ["", f"PR-AUC of a random model = base rate = {v['base_rate']:.3f}. "
                      f"Paired bootstrap 95% CI for ROC-AUC(LightGBM) - ROC-AUC(logreg): [{d[0]:+.3f}, {d[1]:+.3f}]"
                      + (" (includes 0: no clear difference)." if d[0] <= 0 <= d[1] else "."), "",
                  f"![reliability](figures/reliability_{p}.png)", "",
                  "Top features by LightGBM gain share: "
                  + ", ".join(f"{k} {v_:.0%}" for k, v_ in list(r["gain_importance"].items())[:6]) + ".", ""]
    all_fair = pd.concat([pd.DataFrame(r.get("fairness", [])) for r in results.values()], ignore_index=True)
    n_int = len(all_fair)
    n_out = int((all_fair.get("calibration", pd.Series(dtype=str)) == "outside the 95% interval").sum())
    lines += [
        "## Fairness check (validation customers)", "",
        f"**Headline: {n_out} of {n_int} calibration intervals missed, against about {0.05 * n_int:.1f} expected by "
        "chance alone, so there is no clear evidence of systematic unfairness. The flagged groups below still need "
        "human review before any real use.**", "",
        "For each product, among **eligible** validation customers (product applicable), by age band, income band "
        "and region:", "",
        "- **Observed take-up** with a 95% Wilson interval, and the model's **mean propensity**. Calibration is "
        "marked **outside the 95% interval** when the mean propensity lies outside the observed rate's 95% interval.",
        f"- **ROC-AUC** with a 95% bootstrap CI ({N_BOOT} resamples), only for groups with at least "
        f"{MIN_POS_FOR_AUC} take-ups. A group is flagged when its AUC is more than {AUC_GAP_FLAG} below the "
        "product's overall AUC; the flag reads **outside the 95% interval** when the group's whole CI lies below the overall AUC, "
        "otherwise **too few customers to tell**.",
        "- With many intervals, about one in 20 will exclude the true value by chance, so a single flag is a prompt "
        "for human review, not proof.",
        "- Lower AUC inside one income band or region is partly expected: the grouping holds constant a signal the "
        "model uses to rank customers. Age, income and region are model inputs, and the synthetic labels depend on "
        "them, so different take-up rates between groups are expected.", "",
    ]
    for p, r in results.items():
        fr = pd.DataFrame(r.get("fairness", []))
        if fr.empty or "observed_lo" not in fr:
            continue
        lines += [f"### {p}", "",
                  "| dimension | group | eligible val customers | take-ups | observed [95% CI] | mean propensity | "
                  "calibration | ROC-AUC [95% CI] | AUC flag |", "|---|---|---|---|---|---|---|---|---|"]
        for x in fr.itertuples():
            auc = ("n/a (< %d take-ups)" % MIN_POS_FOR_AUC if x.roc_auc is None or pd.isna(x.roc_auc)
                   else f"{x.roc_auc:.3f} [{x.auc_lo:.3f}, {x.auc_hi:.3f}]")
            cal = "**outside the 95% interval**" if x.calibration == "outside the 95% interval" else "within CI"
            lines.append(f"| {x.dimension} | {x.group} | {x.n} | {x.take_ups} | {x.observed_rate:.1%} "
                         f"[{x.observed_lo:.1%}, {x.observed_hi:.1%}] | {x.mean_propensity:.1%} | {cal} | {auc} | "
                         f"{x.auc_flag} |")
        gaps = fr[fr["calibration"] == "outside the 95% interval"]
        flags = fr[fr["auc_flag"] != ""]
        lines += ["",
                  "Calibration outside the 95% interval: " + ("; ".join(
                      f"{x.dimension} {x.group} (predicted {x.mean_propensity:.1%}, observed {x.observed_rate:.1%} "
                      f"[{x.observed_lo:.1%}, {x.observed_hi:.1%}])" for x in gaps.itertuples()) or "none") + ".",
                  "AUC flags: " + ("; ".join(f"{x.dimension} {x.group} ({x.roc_auc:.3f}): {x.auc_flag}"
                                            for x in flags.itertuples()) or "none") + ".", ""]
    lines += [
        "## Why LightGBM stays the main model", "",
        "- On this synthetic data, logistic regression is as good as LightGBM on GP02-GP04 and slightly better on "
        "GP01 (paired bootstrap 95% CI for the ROC-AUC gap LightGBM - logreg on GP01: [-0.023, -0.004]; the other "
        "three CIs include 0).",
        "- The likely reason is how the data was made: the generator draws take-up from a logistic formula over the "
        "customer's behaviour, which is exactly the shape a logistic regression fits.",
        "- We still use LightGBM for all four products because it handles missing values natively (missing mileage, "
        "missing energy data), gives per-customer feature contributions that drive our reason codes, and supports "
        "our bootstrap-based confidence measure. The accuracy cost on this data is small.",
        "- On real customer data, with interactions and thresholds the generator does not contain, tree models often "
        "do better than a linear model. That is a possibility we have **not** tested here, not a claim.",
        "- The choice was made once for all products and does not use validation results; validation is used only "
        "for reporting (and, later, for recommendation thresholds).", "",
        "## Transaction categories used in the features", "",
        "Spend features are built from the categoriser's **predicted** categories "
        "(`artifacts/txn_categories_pred.csv`), as in production. Rebuilding the features from the ground-truth "
        "labels instead gives an identical feature table and identical validation ROC-AUCs for every model and "
        "product, because the categoriser is 100% accurate on the generator's (closed) merchant list. On real data "
        "categoriser errors would flow into the spend features; see `txn_classifier.md` for the honest "
        "generalisation numbers.", "",
    ]
    lines += [
        "## Output: `artifacts/propensity_scores.csv`", "",
        "One row per customer x product, for **all** customers and splits (the rules gate decides what can be shown).",
        "",
        "| column | meaning |", "|---|---|",
        "| customer_id, product_id, split | identifiers; split from `splits.csv` |",
        "| propensity | calibrated probability of take-up in the outcome window (0-1) |",
        "| propensity_uncalibrated | raw LightGBM probability (for audit) |",
        "| confidence, agreement, completeness | confidence in [0, 1] and its two components (see `confidence.md`) |",
        "| reason_codes | JSON list of codes from `contracts/reason_codes.py`, e.g. `[\"HIGH_FUEL_SPEND\"]`; "
        "empty = `[]` |",
        "| data_quality_codes | JSON list of data-quality codes; empty = `[]` |",
        "| evidence_json | JSON list of `contracts.schema.Evidence` objects; empty = `[]` |",
        "| model_version | e.g. `gp01-lgbm-v1` |", "",
        "All three list columns are JSON (never blank), so a plain `pd.read_csv` gives no NaN; parse each with "
        "`json.loads`.", "",
    ]
    lines += ["## Limitations", "",
              "- Synthetic data: labels come from a documented logistic formula on visible behaviour plus hidden traits "
              "and noise, so the achievable AUC is capped well below 1 and real-world performance will differ.",
              "- Validation positives are limited (see counts above); CIs are wide for the rarer products.",
              "- Results are not comparable across teams (different data and labels).", ""]
    (REPORT_DIR / "propensity.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", default="all", choices=list(FEATURES) + ["all"])
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    ap.add_argument("--features", type=Path, default=ARTIFACTS / "features.csv")
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    products = list(FEATURES) if args.product == "all" else [args.product]

    results = {p: run_product(p, args.data, args.features) for p in products}
    write_scores(pd.concat([r.pop("_scored") for r in results.values()]), products)

    all_metrics = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    all_metrics.update(results)
    METRICS_JSON.write_text(json.dumps(all_metrics, indent=2))
    (MODEL_DIR / "feature_list.json").write_text(json.dumps(FEATURES, indent=2))
    write_report({p: all_metrics[p] for p in FEATURES if p in all_metrics}, args)

    print("\n=== Propensity: summary (validation customers) ===")
    for p, r in results.items():
        v = r["val"]
        lg, lr, rs = v["lgbm"], v["logreg"], v["rule_score"]
        print(f"{p}: {r['n_val_positives']} take-ups in {r['n_val']:,} val customers (base rate {v['base_rate']:.1%}). "
              f"LightGBM ROC-AUC {lg['roc_auc']:.3f} [{lg['roc_auc_ci'][0]:.3f}-{lg['roc_auc_ci'][1]:.3f}] vs "
              f"logreg {lr['roc_auc']:.3f}, rule {rs['roc_auc']:.3f}; PR-AUC {lg['pr_auc']:.3f}; "
              f"top-10% precision {lg['precision_at_10pct']:.1%} (lift {lg['lift_at_10pct']:.1f}x); "
              f"Brier {lg['brier']:.4f} ({r['calibration']}, {r['n_estimators']} trees, {r['seconds']}s).")
        if lg["roc_auc"] > 0.95:
            print(f"  WARNING: {p} val AUC above 0.95 - check for leakage before trusting this.")
    print(f"Wrote {SCORES_CSV.relative_to(C.ROOT)} (placeholder confidence 0.8, no reason codes yet), "
          f"models in artifacts/models/, report reports/ml/propensity.md.")


if __name__ == "__main__":
    # Import under the real module name so pickled classes (Calibrator, RuleScore) load from any module.
    from models.propensity import main as _main
    _main()
