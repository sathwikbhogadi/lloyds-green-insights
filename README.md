# Lloyds Green Insights — setup and run

## Requirements

- Python 3.11.
- Node.js 22.12+ and npm.
- Approximately 2 GB free RAM and 1 GB disk space for the full local build.

Commands below use Windows PowerShell. On macOS/Linux, use the corresponding virtual environment paths and npm instead of npm.cmd.

## Install

```powershell
git clone https://github.com/IIIT-ECell/megathon26-cute-pineapples.git
cd megathon26-cute-pineapples
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
```

## Datasets and model weights

No externally hosted datasets or model weights are required. Generate local files with:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

Use run_all.py --quick for a smaller local build, or run_all.py --skip-data to reuse an existing dataset. Generated files are written to data/generated/ and artifacts/.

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
- Vite configuration scan or file-watcher errors: use the build and preview commands above; close unused browser profiles inside frontend/ before development mode.
- Windows blocks a Python extension DLL: use an approved Python environment with the required packages. Do not disable application-control policy.
- Port already in use: use the existing server, or stop it before starting another on that port.
