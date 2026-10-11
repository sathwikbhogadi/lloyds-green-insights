# Green Insights frontend

Two separate React + TypeScript experiences share the existing FastAPI data:

- **Customer:** http://127.0.0.1:5173/customer (also the default `/`). Personal green options, plain-language reasons, estimated impact, next steps and My details. Includes a demo profile switcher; portfolio navigation and model scores stay in the bank workspace.
- **Bank:** http://127.0.0.1:5173/business. Portfolio analytics, impact comparisons, scheme-specific top customer shortlists, segment filters and individual customer lookup.

Stress-test screens and their implementation have been removed from the React frontend. Backend regression tests remain available for development.

## Run

Start the backend from the repository root:

```powershell
python -m uvicorn api.main:app --port 8000
```

From `frontend/` (Node 20.19+ or 22.12+; tested with 22.14 and 24.18):

```powershell
npm.cmd ci
npm.cmd start
```

The production preview runs on port 5173. For hot reload, use `npm.cmd run dev`. Restricted parent-directory permissions in this workspace can prevent the esbuild development scan; production build and preview work. Vite uses a native configuration loader.

The API defaults to localhost:8000. Set `GREEN_API_URL` in the shell launching Vite for a different backend. For separate hosting, build with `VITE_API_URL`, or use a same-origin `/api` reverse proxy. Vite preview is for local demonstration.

## Customer and bank data

Both experiences read the same profile, recommendations and impact calculations from FastAPI. The customer page explains personal options; the bank page aggregates the same opportunities and can inspect individual records. Product selection updates the customer's explanation and impact together. Missing information and human-review cases suppress product actions.

This is a prototype: the customer defaults to C23268. A `?customer=C10241` query parameter is available for demo cases. Separate URLs and navigation are not an authentication or authorization system; authenticated customer identity and bank roles must be enforced by the backend before production use.

All actions open a preview dialog and do not submit an application or account change.

## Gemini explanations

Customer explanations are requested automatically. Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in the repository root `.env`, then restart FastAPI. The backend validates generated explanations and uses standard templates when necessary. The customer sees readable explanations without an API/model control. Bank analytics do not request LLM wording.

The API key remains on the backend. Never put it in Vite environment variables.

## Verification

```powershell
npm.cmd run build
npm.cmd test
node tests/browser-check.mjs
```

The two unit tests verify action gating and formatting of missing versus zero values. The browser check uses an isolated Chrome instance with its DevTools port on 9225, frontend on 5173 and API on 8000. It verifies separate navigation, absent stress-test screens and model scores, shared customer facts, product selection, explanation dialog, human-review action suppression, portfolio split filters, mobile layouts, and error states. Screenshots are saved in ignored `.checks/`.

The React frontend is the maintained interface for both customer and bank experiences.
