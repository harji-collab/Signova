# Runs the automated test suite. Add -Slow to include end-to-end training tests.
param([switch]$Slow)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$marker = if ($Slow) { "not network" } else { "not network and not slow" }
& "$Root\.venv\Scripts\python.exe" -m pytest -m $marker
