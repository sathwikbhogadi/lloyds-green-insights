# Frontend — setup and run

From the repository root, install and build:

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build -- --configLoader runner
```

Run the API in a separate terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Run the local preview:

```powershell
npm.cmd --prefix frontend run preview -- --host 127.0.0.1 --port 5173 --strictPort --configLoader runner
```

- Customer: http://127.0.0.1:5173/customer
- Business: http://127.0.0.1:5173/business

Set GREEN_API_URL before launching Vite if the API is on another host or port. Set VITE_API_URL before building for a separately hosted API. Keep backend secrets out of frontend variables.

For development:

```powershell
npm.cmd --prefix frontend run dev -- --configLoader runner
```

If development scanning encounters restricted directories or locked browser files, use preview instead.

For verification:

```powershell
npm.cmd --prefix frontend test
```

Browser checks require an isolated Chrome DevTools instance on port 9225 and both servers running. From frontend/:

```powershell
node tests/browser-check.mjs
node tests/redesign-check.mjs
```

See the root README for Python installation, data/model generation and startup troubleshooting.
