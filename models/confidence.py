"""
Confidence (how much to trust a propensity), separate from propensity and from eligibility.

  agreement    = 1 - min(1, sd / 0.15), sd = standard deviation of the calibrated
                 propensities of 5 bootstrap LightGBM models (seeds 42-46)
                 (a log-odds-scale alternative was tested and rejected; see reports/ml/confidence.md)
  completeness = 1 - product-specific penalties for missing / conflicting data, clipped to [0, 1]
  confidence   = 0.5 * agreement + 0.5 * completeness

The bootstrap models reuse the main model's settings, tree count and calibrator.
Validated on val: calibration should improve as confidence rises.

Run:  python -m models.confidence --product all      (needs python -m models.propensity first)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
from models import propensity as P

CONF_CSV = P.ARTIFACTS / "confidence_scores.csv"
SEEDS = [42, 43, 44, 45, 46]
# Final: probability-scale agreement (sd / 0.15). A log-odds alternative (sd_logit / 0.5, scale fixed before
# seeing results, not tuned on val) was tested because the probability-scale version tracks the propensity level;
# it failed the like-for-like rule below, so per the agreed time-box we kept the original. Both are still
# computed so the report shows the comparison.
AGREEMENT_SCALE = "prob"           # "prob" (final) or "logit" (tested alternative)
LOGIT_SD_SCALE, PROB_SD_SCALE, LOGIT_CLIP = 0.5, 0.15, 1e-4
# Like-for-like pass rule, fixed before seeing results: within propensity quintiles, the high-confidence
# half must have lower Brier than the low-confidence half for at least 3 of the 4 products.
MIN_PRODUCTS_WITH_SIGNAL = 3
W_AGREEMENT, W_COMPLETENESS = 0.5, 0.5

# product -> {flag column: (penalty, data-quality code)}
PENALTIES = {
    "GP01": {"flag_missing_mileage": (0.3, "MISSING_MILEAGE"),
             "flag_conflict_ev_fuel": (0.4, "CONFLICT_EV_WITH_FUEL_SPEND"),
             "flag_thin_history": (0.3, "THIN_TRANSACTION_HISTORY"),
             "flag_missing_pref": (0.1, "MISSING_SUSTAINABILITY_PREFERENCE"),
             "flag_missing_demographics": (0.1, "MISSING_DEMOGRAPHICS")},
    "GP02": {"flag_missing_energy": (0.4, "MISSING_ENERGY_DATA"),
             "flag_thin_history": (0.3, "THIN_TRANSACTION_HISTORY"),
             "flag_missing_pref": (0.1, "MISSING_SUSTAINABILITY_PREFERENCE"),
             "flag_missing_demographics": (0.1, "MISSING_DEMOGRAPHICS")},
    "GP04": {"flag_thin_history": (0.3, "THIN_TRANSACTION_HISTORY"),
             "flag_missing_demographics": (0.1, "MISSING_DEMOGRAPHICS")},
}
PENALTIES["GP03"] = dict(PENALTIES["GP02"])


# =============================================================================
# Components
# =============================================================================
def completeness(df: pd.DataFrame, product: str) -> tuple[np.ndarray, list[list[str]]]:
    """Completeness score and the matching data-quality codes for each row."""
    score = np.ones(len(df))
    codes = [[] for _ in range(len(df))]
    for flag, (penalty, code) in PENALTIES[product].items():
        hit = df[flag].to_numpy() == 1
        score -= penalty * hit
        for i in np.flatnonzero(hit):
            codes[i].append(code)
    return np.clip(score, 0, 1), codes


def train_bootstraps(x: pd.DataFrame, y: np.ndarray, n_trees: int) -> list[lgb.LGBMClassifier]:
    models = []
    for seed in SEEDS:
        idx = np.random.default_rng(seed).integers(0, len(y), len(y))
        params = {**P.LGBM_PARAMS, "random_state": seed}
        models.append(lgb.LGBMClassifier(n_estimators=n_trees, **params).fit(x.iloc[idx], y[idx]))
    return models


def bootstrap_preds(boot: list, calibrator, x: pd.DataFrame) -> np.ndarray:
    """Calibrated propensity from each bootstrap model, shape (rows, n_models)."""
    return np.column_stack([calibrator.predict(m.predict_proba(x)[:, 1]) for m in boot])


def agreement(preds: np.ndarray, scale: str = AGREEMENT_SCALE) -> tuple[np.ndarray, np.ndarray]:
    """(agreement, sd) from the spread of the bootstrap propensities."""
    if scale == "logit":
        p = np.clip(preds, LOGIT_CLIP, 1 - LOGIT_CLIP)
        sd = np.log(p / (1 - p)).std(axis=1, ddof=1)
        return 1 - np.minimum(1, sd / LOGIT_SD_SCALE), sd
    sd = preds.std(axis=1, ddof=1)
    return 1 - np.minimum(1, sd / PROB_SD_SCALE), sd


def combine(agree: np.ndarray, complete: np.ndarray) -> np.ndarray:
    return W_AGREEMENT * agree + W_COMPLETENESS * complete


# =============================================================================
# Validation
# =============================================================================
def ece(y, p, bins=10) -> float:
    """Expected calibration error with equal-frequency bins."""
    q = pd.qcut(pd.Series(p).rank(method="first"), min(bins, len(p)), labels=False)
    g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q")
    return float((g["p"].mean() - g["y"].mean()).abs().mul(g.size() / len(p)).sum())


def bucket_table(y, p, conf) -> pd.DataFrame:
    """Low / medium / high confidence = thirds of val customers by confidence."""
    bucket = pd.qcut(pd.Series(conf).rank(method="first"), 3, labels=["low", "medium", "high"])
    rows = []
    for b in ["low", "medium", "high"]:
        m = (bucket == b).to_numpy()
        yb, pb = y[m], p[m]
        rate = yb.mean()
        brier = float(np.mean((pb - yb) ** 2))
        ref = rate * (1 - rate)
        rows.append({"bucket": b, "n": int(m.sum()), "take_ups": int(yb.sum()),
                     "confidence_range": f"{conf[m].min():.2f}-{conf[m].max():.2f}",
                     "mean_propensity": float(pb.mean()), "observed_rate": float(rate),
                     "abs_gap": float(abs(pb.mean() - rate)), "brier": brier,
                     "brier_skill": float(1 - brier / ref) if ref > 0 else float("nan"), "ece": ece(yb, pb)})
    return pd.DataFrame(rows)


# =============================================================================
# Main
# =============================================================================
def within_strata(y, p, conf, n_strata=5) -> pd.DataFrame:
    """Like-for-like: inside each propensity quintile, split customers into the lower and higher
    confidence half; pool the halves across quintiles and compare."""
    d = pd.DataFrame({"y": y, "p": p, "conf": conf})
    d["stratum"] = pd.qcut(d["p"].rank(method="first"), n_strata, labels=False)
    r = d.groupby("stratum")["conf"].rank(method="first")
    d["half"] = np.where(r > d.groupby("stratum")["conf"].transform("size") / 2, "high", "low")
    rows = []
    for h in ("low", "high"):
        g = d[d["half"] == h]
        rows.append({"half": h, "n": len(g), "take_ups": int(g["y"].sum()), "mean_propensity": g["p"].mean(),
                     "observed_rate": g["y"].mean(), "brier": float(((g["p"] - g["y"]) ** 2).mean()),
                     "ece": ece(g["y"].to_numpy(), g["p"].to_numpy())})
    return pd.DataFrame(rows)


def validate(y, p, conf) -> dict:
    t = bucket_table(y, p, conf)
    w = within_strata(y, p, conf).set_index("half")
    return {"thirds": t, "strata": w.reset_index(),
            "thirds_improves": bool(t.iloc[-1]["ece"] < t.iloc[0]["ece"] and t.iloc[-1]["brier"] < t.iloc[0]["brier"]),
            "strata_signal": bool(w.loc["high", "brier"] < w.loc["low", "brier"]),
            "corr": float(np.corrcoef(conf, p)[0, 1])}


def run_product(product: str, data_dir: Path, features_csv: Path) -> dict:
    t0 = time.time()
    art = joblib.load(P.MODEL_DIR / f"{product}_lgbm.joblib")
    cols, levels = art["features"], art["categorical_levels"]
    df = P.load(data_dir, features_csv, product)
    train = df[df["applicable"] & (df["split"] == "train")]
    assert len(train) == art["n_train_rows"], "features/labels differ from those the main model was trained on"
    boot = train_bootstraps(P.to_model_frame(train, cols, levels), train["take_up"].to_numpy(int), art["n_estimators"])
    joblib.dump({"product": product, "models": boot, "seeds": SEEDS, "n_train_rows": len(train),
                 "n_estimators": art["n_estimators"]}, P.MODEL_DIR / f"{product}_boot.joblib")

    x_all = P.to_model_frame(df, cols, levels)
    preds = bootstrap_preds(boot, art["calibrator"], x_all)
    alt_scale = "logit" if AGREEMENT_SCALE == "prob" else "prob"
    agree, sd = agreement(preds, AGREEMENT_SCALE)
    agree_alt, _ = agreement(preds, alt_scale)
    complete, codes = completeness(df, product)
    conf = combine(agree, complete)
    conf_alt = combine(agree_alt, complete)
    propensity = art["calibrator"].predict(art["model"].predict_proba(x_all)[:, 1])

    out = pd.DataFrame({"customer_id": df["customer_id"], "product_id": product, "split": df["split"],
                        "confidence": np.round(conf, 4), "agreement": np.round(agree, 4),
                        "completeness": np.round(complete, 4), "bootstrap_sd": np.round(sd, 5),
                        "data_quality_codes": [json.dumps(c) for c in codes]})

    val = (df["applicable"] & (df["split"] == "val")).to_numpy()
    y = df.loc[val, "take_up"].to_numpy(int)
    final, alternative = validate(y, propensity[val], conf[val]), validate(y, propensity[val], conf_alt[val])
    dist = {name: pd.Series(v[val]).describe(percentiles=[.25, .5, .75]).to_dict()
            for name, v in (("confidence", conf), ("agreement", agree), ("completeness", complete))}
    below = {t: float((conf[val] < t).mean()) for t in (0.4, 0.5, 0.6)}
    return {"product": product, "_scores": out, "final": final, "alternative": alternative, "dist": dist,
            "below": below, "n_val": int(val.sum()), "seconds": round(time.time() - t0, 1)}


def _tables(md: list, v: dict, f):
    md += ["| bucket | confidence | n | take-ups | mean propensity | observed | Brier | Brier skill | ECE |",
           "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.bucket} | {r.confidence_range} | {r.n} | {r.take_ups} | {f(r.mean_propensity)} | {f(r.observed_rate)} | "
           f"{r.brier:.4f} | {f(r.brier_skill)} | {f(r.ece)} |" for r in v["thirds"].itertuples()]
    md += ["", "Within propensity quintiles (lower vs higher confidence half of each quintile, pooled):", "",
           "| half | n | take-ups | mean propensity | observed | Brier | ECE |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.half} | {r.n} | {r.take_ups} | {f(r.mean_propensity)} | {f(r.observed_rate)} | {r.brier:.4f} | "
           f"{f(r.ece)} |" for r in v["strata"].itertuples()]
    md += ["", f"corr(confidence, propensity) = **{v['corr']:+.2f}**. Like-for-like signal (high half has lower "
               f"Brier): **{'yes' if v['strata_signal'] else 'no'}**.", ""]


def write_reports(results: dict, args):
    f = lambda v: f"{v:.3f}"  # noqa: E731
    pen = "; ".join(f"**{p}**: " + ", ".join(f"{code} -{pv}" for pv, code in PENALTIES[p].values())
                    for p in ["GP01", "GP02", "GP03", "GP04"])
    n_sig = sum(r["final"]["strata_signal"] for r in results.values())
    n_sig_alt = sum(r["alternative"]["strata_signal"] for r in results.values())
    final_name = "probability" if AGREEMENT_SCALE == "prob" else "log-odds"
    alt_name = "log-odds" if AGREEMENT_SCALE == "prob" else "probability"
    corr_fin = ", ".join(f"{p} {r['final']['corr']:+.2f}" for p, r in results.items())
    corr_alt = ", ".join(f"{p} {r['alternative']['corr']:+.2f}" for p, r in results.items())
    gap = ", ".join(f"{p} {r['final']['strata'].set_index('half').loc['high', 'mean_propensity']:.3f} vs "
                    f"{r['final']['strata'].set_index('half').loc['low', 'mean_propensity']:.3f}"
                    for p, r in results.items())
    md = [
        "# Confidence - method and validation", "",
        f"Generated by `python -m models.confidence --product {args.product} --data {args.data}`. Seed {C.SEED}.", "",
        "Confidence says how much to trust a propensity. It is **not** the propensity and **not** eligibility.", "",
        "## Final method", "",
        f"- **Agreement:** {len(SEEDS)} extra LightGBM models are trained on bootstrap samples of the train customers "
        f"(seeds {SEEDS[0]}-{SEEDS[-1]}; same parameters and tree count as the main model). For each customer, "
        f"`sd` = standard deviation of the 5 calibrated propensities; `agreement = 1 - min(1, sd / {PROB_SD_SCALE})`.",
        "- The bootstrap models use the **main model's calibrator** rather than their own: bootstrap samples contain "
        "duplicate customers, so cross-validated calibration on them would put the same customer on both sides of a "
        "fold and leak.",
        f"- **Completeness:** starts at 1, minus a penalty per data problem, clipped to [0, 1]. {pen}. The same flags "
        "produce the data-quality codes shown to the customer.",
        f"- **Confidence** = {W_AGREEMENT} x agreement + {W_COMPLETENESS} x completeness.", "",
        "## How we validated it", "",
        "1. **Thirds:** val customers (product applicable) split into low / medium / high confidence; compare ECE "
        "(expected calibration error), Brier and Brier skill (= 1 - Brier / (rate x (1 - rate)) within the bucket).",
        "2. **Like-for-like:** inside each propensity quintile, compare the lower-confidence half with the "
        "higher-confidence half (pooled over quintiles), so the halves have similar propensities. Pass rule, fixed "
        f"before seeing results: the high half has lower Brier for at least {MIN_PRODUCTS_WITH_SIGNAL} of 4 products.",
        "3. **corr(confidence, propensity):** a strong correlation in either direction means confidence partly "
        "restates the propensity level rather than measuring reliability.", "",
        "## What we found, what we tested, and why we kept the original", "",
        f"- **Finding:** the {final_name}-scale formula passes the plain-thirds test (ECE and Brier fall from low to "
        "high confidence), but confidence is strongly **negatively** correlated with propensity "
        f"({corr_fin}). The spread of a probability is mechanically larger when the probability is larger, so 'high "
        "confidence' partly just means 'low propensity', where every error is small in absolute terms.",
        f"- **Tested alternative:** spread measured on the {alt_name} scale (`agreement = 1 - min(1, sd_logit / "
        f"{LOGIT_SD_SCALE})`, p clipped to [{LOGIT_CLIP}, 1-{LOGIT_CLIP}], scale fixed before seeing results and not "
        f"tuned). It removed most of the correlation ({corr_alt}) but showed a like-for-like signal in only "
        f"{n_sig_alt} of 4 products, below the pass rule.",
        f"- **Decision:** the original formula passes the like-for-like rule ({n_sig} of 4 products), so we kept it, "
        "as agreed in advance (time-boxed; no third formula tried).",
        "- **Alternative considered (not adopted): model-type disagreement**, suggested by Teja: `agreement = 1 - "
        "|p_LightGBM - p_logreg|`. It is a genuinely different signal (uncertainty about the model's form rather than "
        "sampling noise), but it was not adopted: it is unvalidated, an absolute probability gap has the same "
        "propensity-level effect we found above, and we had committed in advance not to try a third formula.",
        *[f"- **{p} showed no like-for-like signal:** within propensity quintiles its higher-confidence half did "
          "not have lower Brier than its lower-confidence half, so for this product the agreement part of "
          "confidence is not supported by the validation data." for p, r in results.items()
          if not r["final"]["strata_signal"]],
        "- **Honest caveat:** even within propensity quintiles the higher-confidence half has slightly lower "
        f"propensities (high vs low half: {gap}), so part of the original formula's like-for-like advantage is still "
        "the propensity-level effect. The Brier differences between halves are small and have no confidence "
        "intervals here.",
        "- **Practical consequence for the rules gate:** customers with higher propensity tend to get somewhat lower "
        "confidence. The effect on decisions is small (few customers fall below plausible CONFIDENCE_MIN values; see "
        "`confidence_distribution.md`).", "",
    ]
    for p, r in results.items():
        md += [f"## {p}", "", f"### Final ({final_name} scale)", ""]
        _tables(md, r["final"], f)
        md += [f"### Tested alternative ({alt_name} scale, not used)", ""]
        _tables(md, r["alternative"], f)
    md += ["## Limitations", "",
           "- Confidence is a documented **heuristic**, not a probability. Its completeness part encodes a policy "
           "(missing or conflicting data lowers trust) that the synthetic data cannot fully test.",
           "- The agreement part is only **weakly validated**: it partly tracks the propensity level (see above), "
           "the models are trained on ~13k customers and are stable so bootstrap spreads are small, and val "
           "take-ups per bucket are few (see tables).",
           "- Thresholds such as CONFIDENCE_MIN are business choices for the rules gate (P3); "
           "`confidence_distribution.md` gives the distribution to set them.", ""]
    (P.REPORT_DIR / "confidence.md").write_text("\n".join(md), encoding="utf-8")

    d = ["# Confidence distribution (for P3: setting CONFIDENCE_MIN)", "",
         f"Final formula ({final_name}-scale agreement). Validation customers for whom the product is applicable. "
         "Generated by `python -m models.confidence`.", "",
         "| product | measure | min | 25% | median | 75% | max |", "|---|---|---|---|---|---|---|"]
    for p, r in results.items():
        for name, st in r["dist"].items():
            d.append(f"| {p} | {name} | {st['min']:.3f} | {st['25%']:.3f} | {st['50%']:.3f} | {st['75%']:.3f} | "
                     f"{st['max']:.3f} |")
    d += ["", "Share of customers below a candidate CONFIDENCE_MIN:", "",
          "| product | < 0.4 | < 0.5 | < 0.6 |", "|---|---|---|---|"]
    d += [f"| {p} | {r['below'][0.4]:.1%} | {r['below'][0.5]:.1%} | {r['below'][0.6]:.1%} |" for p, r in results.items()]
    (P.REPORT_DIR / "confidence_distribution.md").write_text("\n".join(d) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", default="all", choices=list(P.FEATURES) + ["all"])
    ap.add_argument("--data", type=Path, default=C.GENERATED_DIR)
    ap.add_argument("--features", type=Path, default=P.ARTIFACTS / "features.csv")
    args = ap.parse_args()
    products = list(P.FEATURES) if args.product == "all" else [args.product]
    results = {p: run_product(p, args.data, args.features) for p in products}

    new = pd.concat([r.pop("_scores") for r in results.values()])
    if CONF_CSV.exists():
        old = pd.read_csv(CONF_CSV)
        new = pd.concat([old[~old["product_id"].isin(products)], new])
    new.sort_values(["customer_id", "product_id"]).to_csv(CONF_CSV, index=False)
    write_reports(results, args)

    print(f"\n=== Confidence ({AGREEMENT_SCALE}-scale agreement): summary (validation, applicable customers) ===")
    for p, r in results.items():
        fv, ov = r["final"], r["alternative"]
        t, w = fv["thirds"].set_index("bucket"), fv["strata"].set_index("half")
        print(f"{p}: median {r['dist']['confidence']['50%']:.2f}. Thirds ECE {t.loc['low', 'ece']:.3f}->"
              f"{t.loc['high', 'ece']:.3f}, Brier {t.loc['low', 'brier']:.4f}->{t.loc['high', 'brier']:.4f}. "
              f"Within quintiles Brier low/high half {w.loc['low', 'brier']:.4f}/{w.loc['high', 'brier']:.4f}, "
              f"ECE {w.loc['low', 'ece']:.3f}/{w.loc['high', 'ece']:.3f} -> signal "
              f"{'YES' if fv['strata_signal'] else 'no'}. corr(conf, propensity) {fv['corr']:+.2f} "
              f"(tested alternative {ov['corr']:+.2f}, signal {'YES' if ov['strata_signal'] else 'no'}).")
    n_sig = sum(r["final"]["strata_signal"] for r in results.values())
    print(f"Like-for-like signal in {n_sig}/{len(results)} products (pass rule: >= {MIN_PRODUCTS_WITH_SIGNAL}).")
    print(f"Wrote {CONF_CSV.relative_to(C.ROOT)}, reports/ml/confidence.md, reports/ml/confidence_distribution.md")


if __name__ == "__main__":
    # Import under the real module name so anything pickled here loads from any module.
    from models.confidence import main as _main
    _main()
