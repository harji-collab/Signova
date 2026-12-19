# Starts the Vite dev server on http://127.0.0.1:5173 (proxies /api, /ws, /media to the backend).
$Root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $Root "frontend")
npm run dev
