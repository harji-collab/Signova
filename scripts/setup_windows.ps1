<#
.SYNOPSIS
  One-time SIGNOVA setup on Windows 11 (Python 3.10 + Node.js required).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Cuda   # optional GPU torch
#>
param([switch]$Cuda, [switch]$SkipFrontend, [switch]$SkipAssets)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "== 1/5 Checking Python 3.10 ==" -ForegroundColor Cyan
$py = $null
try { $v = & py -3.10 --version 2>$null; if ($LASTEXITCODE -eq 0) { $py = "py -3.10" } } catch {}
if (-not $py) { throw "Python 3.10 not found. Install it from https://www.python.org/downloads/release/python-31011/ (tick 'Add to PATH')." }
Write-Host "Found $v"

Write-Host "== 2/5 Creating virtual environment .venv ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) { & py -3.10 -m venv .venv }
$vpy = Join-Path $Root ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

Write-Host "== 3/5 Installing Python dependencies (several minutes, ~2.5 GB) ==" -ForegroundColor Cyan
if ($Cuda) {
  Write-Host "Installing CUDA 12.1 build of torch (optional GPU training)"
  & $vpy -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
}
& $vpy -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "Created .env from .env.example" }

if (-not $SkipAssets) {
  Write-Host "== 4/5 Downloading MediaPipe models for offline use ==" -ForegroundColor Cyan
  & $vpy scripts\download_assets.py
}

if (-not $SkipFrontend) {
  Write-Host "== 5/5 Installing frontend dependencies ==" -ForegroundColor Cyan
  if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw "Node.js/npm not found. Install Node.js LTS from https://nodejs.org" }
  Push-Location frontend; npm install; $code = $LASTEXITCODE; Pop-Location
  if ($code -ne 0) { throw "npm install failed" }
}

Write-Host "`nRunning backend tests..." -ForegroundColor Cyan
& $vpy -m pytest -q -m "not network"
Write-Host "`nSetup complete. Start everything with: powershell -ExecutionPolicy Bypass -File scripts\dev.ps1" -ForegroundColor Green
Write-Host "Optional: install Ollama (https://ollama.com/download) then run: ollama pull qwen2.5:3b"
