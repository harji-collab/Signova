# Starts the SIGNOVA API on http://127.0.0.1:8000 (auto-reload in development).
param([switch]$NoReload)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$uvArgs = @("-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000")
if (-not $NoReload) { $uvArgs += @("--reload", "--reload-dir", "backend", "--reload-dir", "ml", "--reload-dir", "integrations") }
& "$Root\.venv\Scripts\python.exe" @uvArgs
