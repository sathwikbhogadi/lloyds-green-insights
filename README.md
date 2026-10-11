# Green Insights

Setup and run instructions. All data is synthetic and generated locally by the code; there are no external
datasets or model weights to download. Overview and documentation: [docs/overview.md](docs/overview.md).

## Requirements
- **Python 3.11** and **Node.js 20.19+ or 22.12+**
- About 2 GB of free RAM and 1 GB of disk for the full build
- Optional: a Google Gemini API key for AI-written explanations (without it, fact-checked template wording is used)

The examples use Windows PowerShell; on macOS/Linux use `source .venv/bin/activate`, `python` and `npm`.

## 1. Install
```powershell
git clone https://github.com/IIIT-ECell/megathon26-cute-pineapples.git
cd megathon26-cute-pineapples
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked, use .\.venv\Scripts\python.exe instead of python below
python -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
```

## 2. Build the data and models (one command, about 7 minutes)
```powershell
python run_all.py            # 20,000 customers: data, categoriser, features, Customer 360, models, scores, carbon results
python run_all.py --quick    # 2,000-customer smoke test (about 1 minute); numbers differ from the reports
```
Options: `--skip-data` (reuse existing data), `--tests` (run the test suite at the end). Outputs go to
`data/generated/` and `artifacts/` (both excluded from Git). The same seed (42) gives the same results on every machine.

## 3. Optional: Gemini explanations
```powershell
Copy-Item .env.example .env
```
Then edit `.env` (it is ignored by Git; the key stays on the backend):
```dotenv
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash
```

## 4. Run
Terminal 1, the API:
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2, the web app:
```powershell
npm.cmd --prefix frontend start
```

| Open | URL |
| --- | --- |
| Customer experience | http://127.0.0.1:5173/customer (demo profiles: `?customer=C23268`, `C10241`, `C10002`, `C10027`) |
| Bank workspace | http://127.0.0.1:5173/business |
| Interactive API docs | http://127.0.0.1:8000/docs |

For hot reload during development use `npm.cmd --prefix frontend run dev`. If the API runs elsewhere, set
`$env:GREEN_API_URL="http://host:8000"` before starting the frontend.

## 5. Checks
```powershell
python -m pytest tests -q
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend test
python scripts/verify_results.py
python scripts/verify_scenarios.py
```
Tests do not need a Gemini key. Some need the built artifacts from step 2.

## Optional products (GP05 Green Investments, GP06 Green Loans)
Built by `run_all.py` as a separate last step (`python -m models.optional`, about 1 minute); the four required
products' results are unchanged. API: `GET /customers/{id}/optional`, `GET /business/optional`.
Method and results: [reports/ml/optional_products.md](reports/ml/optional_products.md).

## Test-set predictions
Produced once: `python -m models.predict --test-predictions` -> `predictions/test_predictions.csv`.

## Troubleshooting
- **Windows blocks `uvicorn.exe` or other launchers** ("Application Control policy"): use the `python -m ...` commands exactly as shown.
- **Port already in use**: stop the other server (Ctrl+C) or use another port (`--port 8001`).
- **API says "not ready"**: run `python run_all.py` first.

## Licence
MIT, see [LICENSE](LICENSE).
