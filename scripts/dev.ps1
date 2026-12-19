# Launches backend and frontend in two new PowerShell windows.
$Root = Split-Path -Parent $PSScriptRoot
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "$Root\scripts\run_backend.ps1"
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "$Root\scripts\run_frontend.ps1"
Write-Host "Backend: http://127.0.0.1:8000/docs   Frontend: http://127.0.0.1:5173"
