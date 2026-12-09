# Lloyds Green Insights

Lloyds Green Insights is Team 218's hackathon prototype for Lloyds PS1. It uses synthetic banking, household and travel data to suggest green products, explain why they may fit, and estimate their annual environmental impact. The customer and business portals share the same recommendation engine.

| Customer portal | Business portal |
| --- | --- |
| Personalised suggestions, eligibility states and reasons | Portfolio totals, an emissions estimate with a range, and a landscape of all six schemes |
| Estimated impact with assumptions and units | Expected take-ups, validation hit rates for the core products, and segment breakdowns |
| Spending breakdown, profile details and demo profile selection | Contact shortlists ranked by interest or estimated CO₂e, with customer profile lookup |

[Customer portal screenshot](docs/customer-preview.png) · [Business portal screenshot](docs/business-preview.png) · [Final report](deliverables/final_report.pdf) · [Slides (PDF)](deliverables/slides.pdf) · [PowerPoint](deliverables/presentation.pptx)

## Green schemes

| ID | Scheme | Scope |
| --- | --- | --- |
| GP01 | EV Finance | Core |
| GP02 | Green Home Loan | Core |
| GP03 | Solar Finance | Core |
| GP04 | Paperless Banking | Core |
| GP05 | Green Investments | Optional. Carbon impact requires fund holdings and is shown as unestimated. |
| GP06 | Green Loans | Optional. Carbon impact is estimated for qualifying home energy upgrades where inputs are available. |

## How it works

1. A seeded generator builds synthetic data. The pipeline categorises transactions, builds Customer 360 profiles and creates model features using records through 31 March 2026.
2. Calibrated LightGBM models estimate take-up for the four core schemes. The fixed customer split is 14,000 for training, 3,000 for validation and 3,000 for testing. Training fits the models and calibration, and validation sets the recommendation thresholds.
3. Deterministic rules apply exclusions and flag missing or conflicting data for review. The impact engine compares baseline and project scenarios using documented factors and assumptions.
4. FastAPI serves the recommendation and evidence to the React and TypeScript portals. Optional Gemini wording is checked against those facts, with a template fallback. Scores, eligibility and impact calculations are produced by the recommendation engine.

See the [project overview](docs/overview.md), [model evaluation](reports/ml/evaluation.md), [impact methodology](reports/carbon/methodology.md) and [optional product evaluation](reports/ml/optional_products.md).

## Results

The saved demo snapshot covers 20,000 synthetic UK customers and approximately 4.39 million transactions. Of 80,000 core product opportunities, 5,632 were recommended and 181 were flagged for human review. The estimated expected annual avoided emissions for the core products were **1,478 tonnes CO₂e**, with an assumption range of **1,072–1,884 tonnes**.

| Scheme | Recommended opportunities | Expected take-ups | Validation hit rate | Validation ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| GP01 EV Finance | 2,580 | 572.8 | 23.0% | 0.792 |
| GP02 Green Home Loan | 1,016 | 247.4 | 23.2% | 0.795 |
| GP03 Solar Finance | 550 | 223.8 | 51.3% | 0.906 |
| GP04 Paperless Banking | 1,486 | 887.4 | 63.6% | 0.844 |
| GP05 Green Investments | 1,377 | 370.2 | — | — |
| GP06 Green Loans | 1,317 | 452.7 | — | — |

Counts represent opportunities and can include the same customer across schemes. Core totals exclude GP05 and GP06. Expected take-up sums modelled probabilities. The emissions range varies impact assumptions, and combined product scenarios may overlap. The validation metrics come from held-out synthetic data. Sources are the [saved demo snapshot](deliverables/assets/submission_data.json) and [model evaluation](reports/ml/evaluation.md).

The portals run as a local demo with synthetic profiles and preview-only actions. A production deployment would require authentication, access controls and real-world validation.

## Requirements

- Python 3.11.
- Node.js 22.12+ and npm.
- Approximately 2 GB free RAM and 1 GB disk space for the full local build.

Commands below use Windows PowerShell. On macOS/Linux, use the corresponding virtual environment paths and npm instead of npm.cmd.

## Install

```powershell
git clone "<repository-url>"
cd "<repository-folder>"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
```

## Datasets and model weights

No externally hosted datasets or model weights are required. Generate local files with:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

Use `run_all.py --quick` for a smaller local build with 2,000 customers, or `run_all.py --skip-data` to reuse the existing generated dataset. Generated files are written to `data/generated/` and `artifacts/`. Use the full build for the demo IDs below. The repository includes product definitions, emissions factors and a small merchant evaluation fixture required by the build.

If matching saved optional scores and their manifest exist under artifacts/optional/ but artifacts/optional_results.csv is missing, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.restore_optional_results
```

## Optional API key

Create .env only if it does not already exist:

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
```

Set GEMINI_API_KEY locally if required. Without a key, the app runs with template explanations. Keep .env out of Git; never place API keys in frontend variables.

## Run

Start the API in one terminal from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Wait for Application startup complete, then start the frontend in another terminal:

```powershell
npm.cmd --prefix frontend run build -- --configLoader runner
npm.cmd --prefix frontend run preview -- --host 127.0.0.1 --port 5173 --strictPort --configLoader runner
```

| Page | Local URL |
| --- | --- |
| Customer | http://127.0.0.1:5173/customer |
| Business | http://127.0.0.1:5173/business |
| API health | http://127.0.0.1:8000/health |
| API documentation | http://127.0.0.1:8000/docs |

For demo profiles, append ?customer=C23268 or ?customer=C10241 to the customer URL. Stop each server with Ctrl+C. Preview is intended for local use.

For hot reload:

```powershell
npm.cmd --prefix frontend run dev -- --configLoader runner
```

If the API uses another address, set GREEN_API_URL in the terminal launching Vite. For a separately hosted frontend, set VITE_API_URL before building.

## Run checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
npm.cmd --prefix frontend test
.\.venv\Scripts\python.exe scripts/verify_results.py
.\.venv\Scripts\python.exe scripts/verify_scenarios.py
```

With the API, frontend and an isolated Chrome DevTools instance on port 9225 running:

```powershell
cd frontend
node tests/browser-check.mjs
node tests/redesign-check.mjs
```

## Rebuild submission files (optional, Windows)

With Segoe UI installed, run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install python-pptx reportlab Pillow PyMuPDF
.\.venv\Scripts\python.exe scripts/build_submission.py
```

The command uses the saved snapshot in deliverables/assets/submission_data.json. If that file is absent, start the API before running it. Outputs are written to deliverables/.

## Startup troubleshooting

- HTTP 500 with a Vite proxy connection error: start the API and wait for startup to finish.
- HTTP 503: build missing local files, or restore matching optional scores using the command above.
- Vite configuration scan or file-watcher errors: use the build and preview commands above. Close unused browser profiles inside `frontend/` before development mode.
- `ModuleNotFoundError: matplotlib`: install `requirements.txt` in the same Python environment used for training and tests.
- scikit-learn model version warning: rebuild the local artifacts using the current Python environment.
- Windows blocks a Python extension DLL: use an approved Python environment with the required packages. Do not disable application-control policy.
- Port already in use: use the existing server, or stop it before starting another on that port.

## Repository layout

| Path | Contents |
| --- | --- |
| `frontend/` | React and TypeScript portals, assets and browser checks |
| `api/`, `contracts/` | FastAPI endpoints, shared schemas and reason codes |
| `data/`, `pipeline/`, `models/` | Synthetic data generator, feature pipeline, scoring and training |
| `engine/`, `llm/` | Eligibility, recommendations, impact, explanation and fallback |
| `tests/`, `scripts/` | Automated tests, verification and submission tooling |
| `docs/`, `reports/`, `deliverables/` | Screenshots, evaluation, report and slides |

## Add collaborators

After creating and pushing the repository, the GitHub owner can invite each teammate from **Settings → Collaborators → Add people**. Search by GitHub username and send the invitation. Access starts when the teammate accepts. [GitHub instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration)

Collaborators can clone the repository once they have access. Keep `.env`, generated data, trained model artifacts, virtual environments and `node_modules` local. The source code is distributed under the [MIT License](LICENSE).
