<div align="center">

# GREEN INSIGHTS
### A greener next step. Backed by evidence.

Personal green banking for customers. A clearer opportunity picture for banks.

![React](https://img.shields.io/badge/React_19-163d2a?style=for-the-badge&logo=react&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-163d2a?style=for-the-badge&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-163d2a?style=for-the-badge&logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_optional-163d2a?style=for-the-badge&logo=googlegemini&logoColor=white)

**Megathon 2026 | Cute Pineapples | Lloyds Problem Statement 1**

[Get running](#get-running) / [How it works](#how-it-works) / [Fresh-clone setup](#fresh-clone-setup) / [Project map](#project-map)

</div>

![Customer experience](docs/customer-preview.png)

## One engine. Two experiences.

Green Insights turns customer banking, travel and home information into explainable green product suggestions. Customers see options and reasons they can understand. Bank colleagues see portfolio patterns and a ranked shortlist for each scheme. Both use the same recommendation and impact engine.

| For customers | For the bank |
| --- | --- |
| Personal green options and plain-language reasons | Portfolio opportunity and impact summaries |
| Estimated annual impact with assumptions | Top 10 customers for a selected scheme |
| Spending breakdown and personal details | Interest and confidence alongside profile links |
| Demo profile switcher | Region, age, income and dataset-split analysis |
| Responsive layout and accessible dialogs | Customer lookup and data-quality visibility |

### Four ways to go greener

| Scheme | Opportunity |
| --- | --- |
| GP01 / EV Finance | Explore switching to an electric vehicle |
| GP02 / Green Home Loan | Explore home energy improvements |
| GP03 / Solar Finance | Explore generating electricity at home |
| GP04 / Paperless Banking | Explore switching to digital statements |

<details>
<summary><strong>See the bank workspace</strong></summary>

![Bank workspace](docs/business-preview.png)

</details>

## Get running

Requires **Python 3.11+** and **Node.js 22.18+**. Run commands from the repository root unless shown otherwise. The examples use PowerShell.

If your generated data and artifacts already exist, start here:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
```

Terminal 1:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
$env:GREEN_API_URL="http://127.0.0.1:8000"
npm.cmd --prefix frontend run dev
```

| Open | URL |
| --- | --- |
| Customer experience | http://127.0.0.1:5173/customer |
| Bank workspace | http://127.0.0.1:5173/business |
| Interactive API docs | http://127.0.0.1:8000/docs |
| Backend health | http://127.0.0.1:8000/health |

For a local production-build preview, replace the frontend command with `npm.cmd --prefix frontend start`. Stop an existing server with Ctrl+C before starting another on the same port. Restart FastAPI after backend or environment changes if you run it without `--reload`.

## Fresh-clone setup

Generated customer data and trained artifacts stay out of Git. After installing dependencies, build them **in this order** using the virtual environment's Python:

```powershell
.\.venv\Scripts\Activate.ps1
python data/generate_synthetic.py
python -m models.txn_classifier
python -m pipeline.features
python -m pipeline.customer360
python -m models.propensity --product all
python -m models.confidence --product all
python -m models.reason_codes_ml
python -m models.predict --all
python -m models.thresholds
python -m engine.recommender
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python`; activation is optional. The full synthetic dataset defaults to 20,000 customers and can require several hundred MB of disk space. For development, the generator accepts `--n 2000`; this rebuilds the dataset, so use it deliberately. Use a customer ID from your generated data when trying a profile.

The same seed, cutoff dates and customer splits are shared across the pipeline. Never use the hidden ground truth in `data/generated/_private/` as model features. See [the ML build notes](reports/ml/HANDOVER_P3.md) for training details and [feature definitions](models/features_spec.md).

## Optional Gemini explanations

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Restart the backend. Customer explanations automatically request AI wording; generated text is checked against the supplied facts, with template explanations as a fallback. Bank analytics and rankings do not require an LLM.

**The key belongs only on the backend.** `.env` is ignored by Git. Never put keys in frontend code or a `VITE_` variable.

## How it works

```mermaid
flowchart LR
    A[Synthetic customer data] --> B[Transaction classification]
    B --> C[Customer 360 and features]
    C --> D[Propensity and confidence]
    D --> E[Rules and recommendation engine]
    C --> E
    E --> F[Impact estimates and evidence]
    F --> G[FastAPI]
    G --> H[Customer experience]
    G --> I[Bank workspace]
    G --> J[Optional Gemini explanations]
    J --> K[Grounding checks and template fallback]
    K --> H
```

- **Suggestions:** calibrated propensity estimates are combined with product rules, data quality and review flags.
- **Shortlists:** recommended customers without human-review flags are ranked by estimated interest, then confidence. Confidence is a heuristic; neither value is credit approval.
- **Impact:** documented factors and assumptions produce annual estimates. Expected impact weights potential impact by propensity; maximum potential assumes adoption.
- **Units matter:** emissions, electricity, paper and digital adoption are separate. EV charging is added electricity demand; solar generation is not labelled energy saved.

This is a **synthetic-data prototype**. Routes and the demo switcher are not authentication. Product actions open previews and do not submit applications or account changes. Portfolio product scenarios can overlap; combined totals are not deduplicated interventions.

## Project map

```text
frontend/          React + TypeScript customer and bank interfaces
api/               FastAPI endpoints and portfolio aggregations
pipeline/          Shared features, splits and Customer 360
models/            Transaction classification, propensity and confidence
engine/            Rules, recommendations and impact calculations
llm/               Gemini integration, grounding, templates and eval cases
contracts/         Shared output schema and reason codes
data/reference/    Product definitions, factors and assumptions
data/generate_synthetic.py
reports/           ML evaluation and impact methodology
tests/             Python regression and integration tests
scripts/           Results and scenario diagnostics
docs/              Dashboard screenshots
Deliverables/      Original project deliverables
```

`data/generated/`, `artifacts/`, `.venv/`, frontend dependencies and build output are local working files, excluded from Git.

## Checks

```powershell
python -m pytest tests -q
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend test
```

Some Python tests require generated data and trained artifacts; their prerequisites are documented in the test modules. Tests do not require a Gemini API key.

The optional [browser smoke check](frontend/tests/browser-check.mjs) requires the frontend server and a separately launched Chrome instance with DevTools on port 9225. See [frontend setup](frontend/README.md#verification).

Diagnostic scripts can be run from any working directory:

```powershell
python scripts/verify_results.py
python scripts/verify_scenarios.py
```

## Explore the evidence

- [Carbon methodology](reports/carbon/methodology.md) and [factor verification](reports/carbon/factor_verification.md)
- [ML evaluation](reports/ml/evaluation.md), [confidence](reports/ml/confidence.md) and [reason codes](reports/ml/reason_codes.md)
- [LLM layer](reports/llm_layer.md) and [output contract](contracts/schema.py)
- [Frontend setup and verification](frontend/README.md)

<div align="center">

**Green Insights / Cute Pineapples / Megathon 2026**

</div>
