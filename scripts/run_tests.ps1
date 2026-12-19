# Runs the automated test suite.
#   (no switch)  fast suite
#   -Slow        also trains small models end-to-end
#   -All         also runs network tests (downloads the Whisper model once and transcribes real speech)
param([switch]$Slow, [switch]$All)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if ($All) {
  & "$Root\.venv\Scripts\python.exe" -m pytest
} else {
  $marker = if ($Slow) { "not network" } else { "not network and not slow" }
  & "$Root\.venv\Scripts\python.exe" -m pytest -m $marker
}
exit $LASTEXITCODE
