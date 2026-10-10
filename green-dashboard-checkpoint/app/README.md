# Dashboard

This is checkpoint 1: shared helpers, sidebar and Customer view. Business dashboard
and Stress tests are labelled placeholders until the next agreed checkpoints.

Hackathon prototype built on synthetic data. Not a Lloyds Banking Group product or
system. All impact figures are modelled estimates.

## Copy into the repository

The working repository was unavailable. These are complete copy-ready files based
on the supplied API contract. No repository branch, commit, or backend change was
made. From your actual repository root, create the branch:

```powershell
git switch -c p5-app
```

Copy `.streamlit/config.toml` and the `app/` Python files and this README into their
matching paths. If using the local checkpoint folder on this computer, this
PowerShell block copies only the listed deliverable files (no Python cache files):

```powershell
$dashboardSource = 'C:\Users\sathwik pc\Documents\green-dashboard-checkpoint'
$dashboardFiles = @(
    '.streamlit/config.toml',
    'app/api_client.py',
    'app/formatting.py',
    'app/labels.py',
    'app/style.py',
    'app/streamlit_app.py',
    'app/views/customer.py',
    'app/README.md'
)
foreach ($dashboardFile in $dashboardFiles) {
    $dashboardTarget = Join-Path (Get-Location) $dashboardFile
    New-Item -ItemType Directory -Path (Split-Path $dashboardTarget -Parent) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $dashboardSource $dashboardFile) -Destination $dashboardTarget
}
if ((Get-Content -LiteralPath requirements.txt) -notcontains 'requests>=2.31') {
    Add-Content -LiteralPath requirements.txt -Value 'requests>=2.31'
}
pip install -r requirements.txt
```

The original requirements file is not included or replaced. Its only requested
addition is `requests>=2.31`.

## Start

Use the project's Python 3.11 environment. With the existing backend artifacts
built, start the API from the repository root:

```powershell
uvicorn api.main:app --port 8000
```

In a second terminal, also from the repository root:

```powershell
streamlit run app/streamlit_app.py
```

Open the URL printed by Streamlit (normally http://localhost:8501). Running from
the repository root ensures Streamlit reads `.streamlit/config.toml`.

If the API is on another laptop, set its actual address before starting the app:

```powershell
$env:GREEN_API_URL = 'http://<that-ip>:8000'
streamlit run app/streamlit_app.py
```

For bash, use `export GREEN_API_URL=http://<that-ip>:8000`. The default is
`http://127.0.0.1:8000`. The frontend never reads `.env` or a Gemini key.

If the API is not ready, the sidebar displays its rebuild hint. The app does not
generate artifacts or rebuild the backend. Successful data responses are cached
for five minutes, health for 15 seconds. Use **Refresh API data** after a rebuild.

## What the tabs show

- **Customer view:** Customer 360, separate interest and confidence estimates,
  evidence, impact estimates with methodology, data dates and the eligibility
  note. Actions are demo toasts only. Typed IDs work across all splits; the split
  selector filters only the first-50 customer list.
- **Business dashboard:** checkpoint placeholder; portfolio KPIs, impact and
  segment comparisons will follow after live Customer view feedback.
- **Stress tests:** checkpoint placeholder; scenario checks and Run all will
  follow after the Business dashboard checkpoint.

## Checkpoint 1 expected result for C23268

All figures below describe the supplied example response; the actual interface
always renders the current API response and contains no demo response fallback.

- Text-only title and challenge subtitle, green theme, visible synthetic-data disclaimer.
- Connected badge, data cutoff **31 Mar 2026** and the outcome window in the sidebar.
- C23268 selected initially; East Midlands, customer since **6 Jan 2022**.
- Customer 360 includes **£4,439.67** fuel spending and **30,000** annual miles.
- EV Finance appears first, with **22.6%** likelihood of interest and **62.0%** confidence.
- Emissions: **4,860 kg CO2e per year (estimate)**. Energy: **9,900 kWh per year
  (estimate)**, explicitly labelled as added EV charging demand, not a saving.
- Evidence and methodology expanders contain values returned by the API.
- **Explore EV options** shows **Recorded (demo)** and does not send an action to the API.
- Green Home Loan appears under **Not suggested**, with **This product is for homeowners.**
- Other products follow their actual API response; the trimmed example does not
  establish their complete displayed content.
- Standard wording is selected initially. The Gemini toggle sends `use_llm=true`
  when enabled; the API decides whether to fall back to template wording.
- Business dashboard and Stress tests clearly show their checkpoint placeholders.

Also check C10027 (no EV action), C10241 (human review, no EV action), and an
unknown customer ID (friendly not-found message). Stop the API and press
**Refresh API data** to check the single API connection error and start command.

## Per-file verification

Helper files are modules, not standalone pages. Their verification commands
below return without output on success; their visible effects appear when the
entry point is run.

| File | Exact command from repo root | Expected result |
| --- | --- | --- |
| `.streamlit/config.toml` | `streamlit run app/streamlit_app.py` | Green primary controls, white page, light sidebar. |
| `app/api_client.py` | `python -m py_compile app/api_client.py` | No output; app displays live API status or one friendly connection error. |
| `app/formatting.py` | `python -m py_compile app/formatting.py` | No output; C23268 uses GBP, UK dates, rounded impact estimates and explicit unavailable values. |
| `app/labels.py` | `python -m py_compile app/labels.py` | No output; C23268 shows readable field labels and the exact reason texts. |
| `app/style.py` | `python -m py_compile app/style.py` | No output; app shows consistent colours, badges, typography and chart styling. |
| `app/views/customer.py` | `python -m py_compile app/views/customer.py` | No output; running the entry point shows the C23268 view described above. |
| `app/streamlit_app.py` | `streamlit run app/streamlit_app.py` | Sidebar, Customer view, two pending tabs, disclaimer. |
| `app/README.md` | `Get-Content app/README.md` | These instructions; no separate UI. |
| `requirements.txt` (one added line) | `pip install -r requirements.txt` | Installs the project's dependencies, including requests. |

## Validation and outstanding API details

- All Python source parses with Python 3.11 grammar. Local execution used
  Python 3.13.14, Streamlit 1.65.0 and Plotly 7.0.0; the repository's actual
  Python 3.11 environment and minimum library versions remain to be checked.
- Ad hoc AppTest checks with mocked HTTP responses passed: C23268 rendering,
  interest/confidence and impact values, customer picker, demo toast without a
  new HTTP request, no action for ruled-out/review/missing-review-flag cases,
  API connection failure, HTTP 404 and HTTP 503, and the visible disclaimer.
- The final `tests/test_app_smoke.py` is deliberately deferred to checkpoint 4.
- Calculated text contrast ratios: white/green **4.64:1**; grey/white **5.10:1**;
  grey/light-grey **4.71:1**; amber/amber-background **4.51:1**. These token checks
  pass AA for normal text; visual browser and projector checks remain with the team.
- The trimmed customer-impact response does not explicitly show an energy
  `meaning` field. The app displays it when returned; otherwise it uses the
  product-specific energy definitions explicitly supplied in the brief. No
  energy value is inferred or combined.
- The supplied GP04 customer example does not show its digital-adoption unit.
  The app requires an API unit for a numerical impact display. If missing, it
  displays **Not available — impact unit was not supplied by the API**.
- No customer-level reason field was specified for all NOT_RECOMMENDED cases.
  The app uses `not_suggested.reason` and returned rule/data-quality codes; if
  absent, it says **Reason: Not available from the API** without inferring why.
- The business endpoint does not show complete aggregate methodology fields.
  Its supplied `impact_label` will be used in the next checkpoint; missing
  methodology will be reported, not reconstructed in the frontend.
- The example generation timestamp has no time zone. The app preserves the
  supplied time and labels the missing time zone rather than assuming UTC.

The repository source files could not be retrieved, so compatibility with their
full responses must be confirmed against the live API at this checkpoint.
