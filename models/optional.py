"""
Optional products GP05 Green Investments and GP06 Green Loans.

Built and reported separately from the four required products: this module only reads the core outputs
(artifacts/features.csv, splits, raw data) and writes its own files, so GP01-GP04 results never change.

Same method as the required products (models.propensity / models.confidence / models.thresholds):
  - LightGBM, n_estimators by 5-fold CV on train, out-of-fold calibration (isotonic vs sigmoid by CV Brier)
  - baselines: prevalence, logistic regression; validation AUC / PR-AUC with bootstrap CIs
  - confidence = 0.5 * bootstrap agreement + 0.5 * data completeness
  - threshold = max F1 on validation, at most the top 20% recommended
  - reason codes = model contributions (pred_contrib) that are also true facts about the customer
Impact (honest):
  - GP05: never a number. Financed emissions of an investment depend on the fund's holdings (PCAF), which
    we do not have, so status is INSUFFICIENT_DATA with the reason.
  - GP06: only when the customer owns their home and spends on home improvement, the deterministic Green
    Home calculation is reused and labelled as the assumed loan purpose; otherwise INSUFFICIENT_DATA.

Run (after python run_all.py):  python -m models.optional
Outputs: artifacts/features_optional.csv, artifacts/optional_results.csv, artifacts/optional_thresholds.json,
         reports/ml/optional_metrics.json, reports/ml/optional_products.md
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
from contracts.schema import Evidence, ImpactEstimate, Opportunity, OpportunityResult, Status

FEATURES_OPT = (C.ROOT / "artifacts") / "features_optional.csv"
RESULTS_CSV = (C.ROOT / "artifacts") / "optional_results.csv"
THRESHOLDS_JSON = (C.ROOT / "artifacts") / "optional_thresholds.json"
METRICS_JSON = (C.ROOT / "reports" / "ml") / "optional_metrics.json"
REPORT_MD = (C.ROOT / "reports" / "ml") / "optional_products.md"
CONFIDENCE_MIN = 0.6
MODEL_VERSION = "v1"
PERIOD = (C.HISTORY_START, C.CUTOFF_DATE)

OPPORTUNITY = {"GP05": Opportunity.GREEN_INVESTMENTS, "GP06": Opportunity.GREEN_LOANS}
ACTION = {"GP05": "Explore green investments", "GP06": "Explore green loan options"}
FLAGS = ["flag_missing_pref", "flag_thin_history", "flag_missing_demographics"]
FEATURES = {
    "GP05": ["has_investments", "savings_investment_balance", "n_products", "income_band_ord", "age",
             "sustainability_pref_ord", "digital_usage_ord", "digital_txn_mean", "region"] + FLAGS,
    "GP06": ["has_personal_loan", "has_credit_card", "spend_home_improvement_12m", "shared_bike_trips_12m",
             "home_owner", "income_band_ord", "age", "sustainability_pref_ord", "region"] + FLAGS,
}
PENALTIES = {pid: {"flag_thin_history": (0.3, "THIN_TRANSACTION_HISTORY"),
                   "flag_missing_pref": (0.1, "MISSING_SUSTAINABILITY_PREFERENCE"),
                   "flag_missing_demographics": (0.1, "MISSING_DEMOGRAPHICS")} for pid in FEATURES}
# reason code -> the model features whose contributions count towards it
CODES = {
    "GP05": {"EXISTING_INVESTMENTS": ["has_investments"],
             "HIGH_SAVINGS_BALANCE": ["savings_investment_balance"],
             "HIGH_DIGITAL_ACTIVITY": ["digital_usage_ord", "digital_txn_mean"],
             "SUSTAINABILITY_PREFERENCE": ["sustainability_pref_ord"]},
    "GP06": {"GREEN_USE_CASE": ["spend_home_improvement_12m", "shared_bike_trips_12m"],
             "EXISTING_BORROWING": ["has_personal_loan", "has_credit_card"],
             "SUSTAINABILITY_PREFERENCE": ["sustainability_pref_ord"]},
}
TOP_K = 3
BIKE = r"LIME\*RIDE|SANTANDER CYCLES"


# =============================================================================
# Features (extra columns on top of the core feature table; core table is never modified)
# =============================================================================
def build_features(data: Path = C.GENERATED_DIR, core_csv: Path = (C.ROOT / "artifacts") / "features.csv") -> pd.DataFrame:
    f = pd.read_csv(core_csv)
    ids = pd.Index(f["customer_id"])
    cutoff = pd.Timestamp(C.CUTOFF_DATE)
    prod = pd.read_csv(data / "products.csv", parse_dates=["start_date"])
    prod = prod[(prod["status"] == "active") & (prod["start_date"] <= cutoff)]
    has = lambda name: ids.isin(prod.loc[prod["product"] == name, "customer_id"]).astype(int)  # noqa: E731
    bal = prod[prod["product"].isin(["INVESTMENTS", "SAVINGS"])].groupby("customer_id")["balance"].sum()
    txn = pd.read_csv(data / "transactions.csv", usecols=["customer_id", "date", "merchant_description",
                                                          "debit_credit"], parse_dates=["date"])
    txn = txn[(txn["date"] <= cutoff) & (txn["debit_credit"] == "D")]
    trips = txn[txn["merchant_description"].str.upper().str.contains(BIKE)].groupby("customer_id").size()
    months = f["months_observed"].clip(lower=1).to_numpy()
    out = f.copy()
    out["has_personal_loan"] = has("PERSONAL_LOAN")
    out["has_credit_card"] = has("CREDIT_CARD")
    out["savings_investment_balance"] = ids.map(bal).fillna(0).round(2).to_numpy()
    out["shared_bike_trips_12m"] = np.round(ids.map(trips).fillna(0).to_numpy() * 12 / np.minimum(months, 12) * 1.0, 1)
    out["eligible_green_use_case"] = ((out["spend_home_improvement_12m"].fillna(0) > 0)
                                      | (out["shared_bike_trips_12m"] > 0)).astype(int)
    return out


def rule_outs(f: pd.DataFrame, pid: str) -> pd.Series:
    """Data rule-outs (rules gate, not the model). GP05 has none; GP06 needs a visible green purpose."""
    # dtype=object keeps None as None (pandas 3 would otherwise infer a string dtype and turn None into NaN)
    if pid == "GP06":
        codes = [None if ok == 1 else "NO_ELIGIBLE_USE_CASE" for ok in f["eligible_green_use_case"]]
        return pd.Series(codes, index=f.index, dtype=object)
    return pd.Series([None] * len(f), index=f.index, dtype=object)


def load(feats: pd.DataFrame, data: Path, pid: str) -> pd.DataFrame:
    lab = pd.read_csv(data / "labels_takeup_optional.csv", usecols=["customer_id", "product_id", "applicable", "take_up"])
    lab = lab[lab["product_id"] == pid].drop(columns="product_id")
    spl = pd.read_csv(data / "splits.csv")
    df = feats.merge(spl, on="customer_id", how="left").merge(lab, on="customer_id", how="left")
    assert df["split"].notna().all() and df["applicable"].notna().all(), "features/splits/labels do not line up"
    df["applicable"] = df["applicable"].astype(bool)
    return df


# =============================================================================
# Training
# =============================================================================
def train_product(pid: str, feats: pd.DataFrame, data: Path) -> dict:
    from models import confidence as K, propensity as P, thresholds as T
    t0 = time.time()
    cols = FEATURES[pid]
    assert not (set(cols) & P.FORBIDDEN)
    df = load(feats, data, pid)
    pop = df[df["applicable"]]
    train, val = pop[pop["split"] == "train"], pop[pop["split"] == "val"]
    y_tr, y_va = train["take_up"].to_numpy(int), val["take_up"].to_numpy(int)
    levels = {c: sorted(train[c].dropna().unique().tolist()) for c in cols if c in P.CATEGORICAL}
    x_tr, x_va, x_all = (P.to_model_frame(d, cols, levels) for d in (train, val, df))

    prevalence = float(y_tr.mean())
    logreg = P.make_logreg(cols).fit(train[cols], y_tr)
    oof, best_iters = P.cv_lgbm(x_tr, y_tr)
    n_trees = int(round(np.mean(best_iters)))
    calib_method, calib_scores = P.choose_calibration(oof, y_tr)
    calibrator = P.Calibrator(calib_method).fit(oof, y_tr)
    model = lgb.LGBMClassifier(n_estimators=n_trees, **P.LGBM_PARAMS).fit(x_tr, y_tr)
    boot = K.train_bootstraps(x_tr, y_tr, n_trees)

    raw_va = model.predict_proba(x_va)[:, 1]
    p_va = calibrator.predict(raw_va)
    scores = {"prevalence": np.full(len(y_va), prevalence), "logreg": logreg.predict_proba(val[cols])[:, 1],
              "lgbm_uncalibrated": raw_va, "lgbm": p_va}
    res = P.evaluate(y_va, scores, {"prevalence", "logreg", "lgbm_uncalibrated", "lgbm"},
                     np.random.default_rng(C.SEED))
    P.FIG_DIR.mkdir(parents=True, exist_ok=True)
    P.reliability_plot(y_va, {"LightGBM (calibrated)": p_va, "Logistic regression": scores["logreg"]},
                       f"{pid} reliability (val)", P.FIG_DIR / f"reliability_{pid}.png")
    thr = T.choose_threshold(y_va, p_va)
    importance = pd.Series(model.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    importance = (importance / importance.sum()).round(4)

    raw_all = model.predict_proba(x_all)[:, 1]
    prop = calibrator.predict(raw_all)
    agree, _ = K.agreement(K.bootstrap_preds(boot, calibrator, x_all))
    complete, dq = completeness(df, pid)
    conf = K.combine(agree, complete)
    contrib = model.booster_.predict(x_all, num_iteration=model.booster_.best_iteration or None, pred_contrib=True)
    version = f"{pid.lower()}-lgbm-{MODEL_VERSION}"

    P.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"product": pid, "features": cols, "categorical_levels": levels, "model_version": version}
    joblib.dump({**meta, "model": model, "calibrator": calibrator, "calibration_method": calib_method,
                 "n_estimators": n_trees, "train_prevalence": prevalence}, P.MODEL_DIR / f"{pid}_lgbm.joblib")
    joblib.dump({**meta, "models": boot}, P.MODEL_DIR / f"{pid}_boot.joblib")

    return {"product": pid, "opportunity": OPPORTUNITY[pid].value, "n_applicable": int(len(pop)),
            "n_not_applicable": int((~df["applicable"]).sum()), "n_train": int(len(train)),
            "n_train_positives": int(y_tr.sum()), "train_take_up": prevalence, "n_val": int(len(val)),
            "n_val_positives": int(y_va.sum()), "n_estimators": n_trees, "calibration": calib_method,
            "calibration_cv_brier": calib_scores, "val": res, "threshold": thr,
            "gain_importance": importance.to_dict(), "seconds": round(time.time() - t0, 1),
            "_df": df, "_prop": prop, "_conf": conf, "_dq": dq, "_contrib": contrib[:, :len(cols)],
            "_version": version}


def completeness(df: pd.DataFrame, pid: str) -> tuple[np.ndarray, list[list[str]]]:
    score, codes = np.ones(len(df)), [[] for _ in range(len(df))]
    for flag, (penalty, code) in PENALTIES[pid].items():
        hit = df[flag].fillna(0).to_numpy() == 1
        score -= penalty * hit
        for i in np.flatnonzero(hit):
            codes[i].append(code)
    return np.clip(score, 0, 1), codes


# =============================================================================
# Explanations
# =============================================================================
def percentiles(feats: pd.DataFrame, data: Path) -> dict[str, np.ndarray]:
    spl = pd.read_csv(data / "splits.csv")
    tr = feats[feats["customer_id"].isin(spl.loc[spl["split"] == "train", "customer_id"])]
    return {c: np.sort(tr[c].dropna().to_numpy(float))
            for c in ("savings_investment_balance", "digital_txn_mean", "spend_home_improvement_12m")}


def _top_share(v: float, ref: np.ndarray) -> int:
    return max(1, int(np.ceil(100 * (1 - np.searchsorted(ref, v, side="right") / len(ref)))))


def conditions(row: pd.Series, pct: dict) -> dict[str, bool]:
    """A code may only be shown when it is a true fact about the customer."""
    q75 = lambda c: float(np.quantile(pct[c], 0.75)) if len(pct[c]) else np.inf  # noqa: E731
    return {
        "EXISTING_INVESTMENTS": row["has_investments"] == 1,
        "HIGH_SAVINGS_BALANCE": row["savings_investment_balance"] >= q75("savings_investment_balance") > 0,
        "HIGH_DIGITAL_ACTIVITY": row["digital_usage_ord"] == 2 or (row["digital_txn_mean"] >= q75("digital_txn_mean")),
        "SUSTAINABILITY_PREFERENCE": row["sustainability_pref_ord"] == 2,
        "GREEN_USE_CASE": row["eligible_green_use_case"] == 1,
        "EXISTING_BORROWING": row["has_personal_loan"] == 1 or row["has_credit_card"] == 1,
    }


def select_codes(pid: str, contrib_row: np.ndarray, row: pd.Series, pct: dict) -> list[str]:
    cols = FEATURES[pid]
    cond = conditions(row, pct)
    total = {code: sum(contrib_row[cols.index(c)] for c in feats) for code, feats in CODES[pid].items()}
    ranked = sorted((v, code) for code, v in total.items() if v > 0 and cond[code])
    return [code for _, code in reversed(ranked)][:TOP_K]


def evidence(codes: list[str], row: pd.Series, pct: dict) -> list[Evidence]:
    ev = lambda code, feature, value, unit, comparison, table: Evidence(  # noqa: E731
        code=code, feature=feature, value=None if pd.isna(value) else float(value), unit=unit,
        comparison=comparison, source_table=table, period_start=PERIOD[0], period_end=PERIOD[1])
    out = []
    for code in codes:
        if code == "EXISTING_INVESTMENTS":
            out.append(ev(code, "has_investments", 1, None, "active investment product", "products"))
        elif code == "HIGH_SAVINGS_BALANCE":
            v = row["savings_investment_balance"]
            out.append(ev(code, "savings_investment_balance", round(v, 2), "GBP",
                          f"top {_top_share(v, pct['savings_investment_balance'])}% of customers", "products"))
        elif code == "HIGH_DIGITAL_ACTIVITY":
            v = row["digital_txn_mean"]
            out.append(ev(code, "digital_txn_mean", None if pd.isna(v) else round(v, 1), "per month",
                          None if pd.isna(v) else f"top {_top_share(v, pct['digital_txn_mean'])}% of customers",
                          "digital_usage"))
        elif code == "SUSTAINABILITY_PREFERENCE":
            out.append(ev(code, "sustainability_pref_ord", 2, None, "self-reported: high", "customers"))
        elif code == "GREEN_USE_CASE":
            hi, trips = row["spend_home_improvement_12m"], row["shared_bike_trips_12m"]
            if hi > 0:
                out.append(ev(code, "spend_home_improvement_12m", round(hi, 2), "GBP",
                              f"top {_top_share(hi, pct['spend_home_improvement_12m'])}% of customers", "transactions"))
            if trips > 0:
                out.append(ev(code, "shared_bike_trips_12m", trips, "trips/year", None, "transactions"))
        elif code == "EXISTING_BORROWING":
            if row["has_personal_loan"] == 1:
                out.append(ev(code, "has_personal_loan", 1, None, "active personal loan", "products"))
            if row["has_credit_card"] == 1:
                out.append(ev(code, "has_credit_card", 1, None, "active credit card", "products"))
    return out


# =============================================================================
# Impact (deterministic, honest)
# =============================================================================
GP05_REASON = ("Avoided or financed emissions of an investment depend on the fund's holdings and attribution "
               "(PCAF financed-emissions standard); fund holdings are not in our data, so no number is given.")
GP06_ASSUMPTION = ("Assumes the green loan funds the same retrofit measures as the Green Home product; the real "
                   "purpose is only known at application.")


def _no_number(status: str, reason: str, inputs: dict) -> ImpactEstimate:
    return ImpactEstimate(metric="emissions_kg_co2e", value=None, unit="kg CO2e", status=status,
                          formula=f"not calculated: {reason}", inputs=inputs, assumptions=[reason])


def impact(pid: str, row: pd.Series, ruled_out: bool, factors) -> list[ImpactEstimate]:
    if ruled_out:
        return [_no_number("NOT_APPLICABLE", "no eligible green purpose for a loan in the data", {})]
    if pid == "GP05":
        return [_no_number("INSUFFICIENT_DATA", GP05_REASON,
                           {"savings_investment_balance": float(row["savings_investment_balance"])})]
    hi = row["spend_home_improvement_12m"]
    if row["home_owner"] == 1 and hi > 0:
        from engine.carbon import gp02_green_home
        est = next(e for e in gp02_green_home(row.to_dict(), factors) if e.metric == "emissions_kg_co2e")
        return [est.model_copy(update={"assumptions": [GP06_ASSUMPTION, *est.assumptions],
                                       "inputs": {**est.inputs, "spend_home_improvement_12m": float(hi)}})]
    reason = ("loan purpose looks like shared bikes / small items or the home is not owned; no reliable "
              "baseline to estimate avoided emissions")
    return [_no_number("INSUFFICIENT_DATA", reason, {"spend_home_improvement_12m": float(hi),
                                                      "shared_bike_trips_12m": float(row["shared_bike_trips_12m"])})]


# =============================================================================
# Scoring every customer
# =============================================================================
def score_all(res: dict, feats_pct: dict, factors) -> pd.DataFrame:
    pid, df = res["product"], res["_df"]
    thr = res["threshold"]["threshold"]
    ro = rule_outs(df, pid)
    rows = []
    for i, row in enumerate(df.itertuples(index=False)):
        r = df.iloc[i]
        p, conf, dq = float(res["_prop"][i]), float(res["_conf"][i]), res["_dq"][i]
        common = dict(opportunity=OPPORTUNITY[pid], product_id=pid, model_version=res["_version"],
                      data_quality_codes=dq)
        code = ro.iloc[i]
        if isinstance(code, str) and code:
            o = OpportunityResult(**common, status=Status.RULED_OUT, rule_out_codes=[code],
                                  impact=impact(pid, r, True, factors))
        else:
            codes = select_codes(pid, res["_contrib"][i], r, feats_pct)
            status = (Status.INSUFFICIENT_DATA if conf < CONFIDENCE_MIN
                      else Status.RECOMMENDED if p >= thr else Status.NOT_RECOMMENDED)
            o = OpportunityResult(**common, status=status, propensity=round(p, 4), confidence=round(conf, 4),
                                  reason_codes=codes, evidence=evidence(codes, r, feats_pct),
                                  impact=impact(pid, r, False, factors),
                                  action=ACTION[pid] if status == Status.RECOMMENDED else None)
        e = o.impact[0]
        rows.append({"customer_id": row.customer_id, "product_id": pid, "split": row.split,
                     "status": o.status.value, "propensity": o.propensity, "confidence": o.confidence,
                     "emissions_kg_co2e": e.value, "emissions_status": e.status,
                     "result_json": o.model_dump_json()})
    return pd.DataFrame(rows).astype({"emissions_kg_co2e": float})


# =============================================================================
# Report
# =============================================================================
def _ci(m, k):
    return f"{m[k]:.3f} [{m[k + '_ci'][0]:.3f}, {m[k + '_ci'][1]:.3f}]"


def write_report(results: dict, scored: pd.DataFrame):
    md = ["# Optional products: GP05 Green Investments, GP06 Green Loans", "",
          "Built separately from the four required products (`python -m models.optional`); GP01-GP04 results are "
          "unchanged. Same method: LightGBM with CV-chosen trees, out-of-fold calibration, bootstrap "
          "confidence, max-F1 threshold capped at the top 20%, reason codes only when they are true facts.", "",
          "Labels are synthetic (generated with their own random stream, `data/generate_synthetic.py`, "
          "`optional_labels`). Metrics are on the validation split; the test split is not used.", ""]
    md += ["| Product | Applicable | Val take-up | LightGBM ROC-AUC [95% CI] | PR-AUC [95% CI] | Logistic ROC-AUC | "
           "Brier (LGBM) | Threshold | Val precision | Val recall |", "|---" * 10 + "|"]
    for pid, r in results.items():
        v, t = r["val"], r["threshold"]
        md.append(f"| {pid} {r['opportunity']} | {r['n_applicable']:,} | {v['base_rate']:.3f} | {_ci(v['lgbm'], 'roc_auc')} "
                  f"| {_ci(v['lgbm'], 'pr_auc')} | {v['logreg']['roc_auc']:.3f} | {v['lgbm']['brier']:.4f} "
                  f"| {t['threshold']:.3f} | {t['val_precision']:.3f} | {t['val_recall']:.3f} |")
    md += ["", "## Status counts (all customers)", "", "| Product | " + " | ".join(s.value for s in Status) + " |",
           "|---" * (len(Status) + 1) + "|"]
    for pid in results:
        c = scored[scored["product_id"] == pid]["status"].value_counts()
        md.append(f"| {pid} | " + " | ".join(f"{int(c.get(s.value, 0)):,}" for s in Status) + " |")
    md += ["", "## Top features (gain share)", ""]
    for pid, r in results.items():
        top = ", ".join(f"{k} {v:.2f}" for k, v in list(r["gain_importance"].items())[:5])
        md.append(f"- **{pid}**: {top}")
    gp06 = scored[(scored["product_id"] == "GP06") & (scored["status"] == "RECOMMENDED")]
    md += ["", "## Impact", "",
           f"- **GP05**: no number, ever. {GP05_REASON}",
           f"- **GP06**: a number only for home owners with home-improvement spending, reusing the deterministic "
           f"Green Home calculation. {GP06_ASSUMPTION} Recommended GP06 customers with a number: "
           f"{int(gp06['emissions_kg_co2e'].notna().sum()):,} of {len(gp06):,}.",
           "- **Rule-out**: GP06 needs a visible green purpose (home-improvement spending or shared-bike trips); "
           "otherwise RULED_OUT with `NO_ELIGIBLE_USE_CASE`. GP05 has no data rule-out.", ""]
    (C.ROOT / "reports" / "ml").mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")


def main():
    from models import thresholds as T
    from engine.factors import Factors
    t0 = time.time()
    data = C.GENERATED_DIR
    if not (data / "labels_takeup_optional.csv").exists():
        raise SystemExit("labels_takeup_optional.csv missing: regenerate the data (python run_all.py)")
    feats = build_features(data)
    FEATURES_OPT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(FEATURES_OPT, index=False)
    pct = percentiles(feats, data)
    factors = Factors.load()
    results, frames = {}, []
    for pid in C.OPTIONAL_PRODUCTS:
        r = train_product(pid, feats, data)
        frames.append(score_all(r, pct, factors))
        results[pid] = r
        print(f"{pid}: val ROC-AUC {r['val']['lgbm']['roc_auc']:.3f} (logreg {r['val']['logreg']['roc_auc']:.3f}), "
              f"threshold {r['threshold']['threshold']:.3f}, {r['seconds']}s")
    scored = pd.concat(frames, ignore_index=True).sort_values(["customer_id", "product_id"]).reset_index(drop=True)
    scored.to_csv(RESULTS_CSV, index=False)
    public = {pid: {k: v for k, v in r.items() if not k.startswith("_")} for pid, r in results.items()}
    THRESHOLDS_JSON.write_text(json.dumps({"method": T.METHOD, "confidence_min": CONFIDENCE_MIN,
                                           "products": {p: r["threshold"] for p, r in public.items()}}, indent=2))
    METRICS_JSON.write_text(json.dumps(public, indent=2, default=float))
    write_report(results, scored)
    print(scored.groupby(["product_id", "status"]).size().to_string())
    print(f"Wrote {RESULTS_CSV.name}, {REPORT_MD.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    from models.optional import main as _main
    _main()
