"""
Rebuild everything from scratch, in order: data -> categoriser -> features -> Customer 360 -> models ->
confidence -> reason codes -> scores -> thresholds -> recommendations (results.db).

  python run_all.py                 # full run: 20,000 customers (~7 min, ~2 GB RAM)
  python run_all.py --quick         # smoke run: 2,000 customers (~1 min); numbers differ from the reports
  python run_all.py --skip-data     # reuse existing data/generated (skip the generator)
  python run_all.py --tests         # also run the test suite at the end

Outputs: data/generated/ (synthetic data) and artifacts/ (models, scores, thresholds, results.db).
Test-set predictions (predictions/test_predictions.csv) are produced separately, once, after the freeze:
  python -m models.predict --test-predictions
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def steps(quick: bool, skip_data: bool) -> list[tuple[str, list[str]]]:
    gen = ["data/generate_synthetic.py"] + (["--n", "2000"] if quick else [])
    out = [] if skip_data else [("Generate synthetic data", gen)]
    return out + [
        ("Categorise transactions", ["-m", "models.txn_classifier"]),
        ("Build features", ["-m", "pipeline.features"]),
        ("Build Customer 360", ["-m", "pipeline.customer360"]),
        ("Train propensity models", ["-m", "models.propensity", "--product", "all"]),
        ("Confidence (bootstrap models)", ["-m", "models.confidence", "--product", "all"]),
        ("Reason-code percentiles", ["-m", "models.reason_codes_ml"]),
        ("Score all customers", ["-m", "models.predict", "--all"]),
        ("Recommendation thresholds", ["-m", "models.thresholds"]),
        ("Carbon sensitivity (+/-20% per input)", ["-m", "engine.sensitivity"]),
        ("Rules gate + carbon engine -> results.db", ["-m", "engine.recommender"]),
        ("Optional products GP05/GP06 (separate outputs)", ["-m", "models.optional"]),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2,000 customers instead of 20,000 (smoke test)")
    ap.add_argument("--skip-data", action="store_true", help="reuse existing data/generated")
    ap.add_argument("--tests", action="store_true", help="run pytest at the end")
    args = ap.parse_args()
    if sys.version_info[:2] != (3, 11):
        print(f"Note: tested with Python 3.11; you are running {sys.version.split()[0]}.")

    plan = steps(args.quick, args.skip_data)
    if args.tests:
        plan.append(("Run tests", ["-m", "pytest", "tests", "-q"]))
    t0 = time.time()
    for i, (name, cmd) in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] {name}: python {' '.join(cmd)}", flush=True)
        t = time.time()
        rc = subprocess.run([sys.executable, *cmd], cwd=ROOT).returncode
        if rc != 0:
            sys.exit(f"\nFAILED at step {i} ({name}), exit code {rc}. Fix the error above, then rerun "
                     f"(add --skip-data to reuse the generated data).")
        print(f"    done in {time.time() - t:.0f}s", flush=True)

    print(f"\nAll {len(plan)} steps finished in {(time.time() - t0) / 60:.1f} min"
          + (" (QUICK run: 2,000 customers, numbers differ from the reports)." if args.quick else "."))
    print("Start the API:  python -m uvicorn api.main:app --port 8000   (docs at http://127.0.0.1:8000/docs)")


if __name__ == "__main__":
    main()
