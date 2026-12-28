# Windows DEVELOPMENT setup (PowerShell). Production runs on Linux.
# Native Windows is fine for backend/frontend development, but MariaDB,
# PostgreSQL, Redis and Qdrant are best run in WSL2 (Ubuntu) or as authorized
# remote services — some Python wheels (onnxruntime/fastembed stack) also
# behave more predictably under WSL2. Do not treat native Windows as a
# supported production platform for this stack.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\windows_dev.ps1 [-Check]
param([switch]$Check)
$Root = Split-Path -Parent $PSScriptRoot
function Show-Cmd($Name, $Cmd) {
  $c = Get-Command $Cmd -ErrorAction SilentlyContinue
  if ($c) { Write-Host "OK      $Name" } else { Write-Host "MISSING $Name ($Cmd)" }
}
Show-Cmd "Python 3.12" python
Show-Cmd "Node.js 24" node
Show-Cmd "npm" npm
Show-Cmd "WSL2 (for MariaDB/PostgreSQL/Redis/Qdrant)" wsl
if ($Check) { exit 0 }
if (-not (Test-Path "$Root\.venv")) { python -m venv "$Root\.venv" }
& "$Root\.venv\Scripts\pip.exe" install -r "$Root\backend\requirements.lock.txt"
Push-Location "$Root\frontend"; npm ci; npm run build; Pop-Location
if (-not (Test-Path "$Root\.env")) { Copy-Item "$Root\.env.example" "$Root\.env"; Write-Host "Created .env - edit it before starting." }
Write-Host "Start backend:  .venv\Scripts\uvicorn.exe app.main:app --app-dir backend --port 8000"
Write-Host "Services: run MariaDB/PostgreSQL/Redis/Qdrant in WSL2 Ubuntu using scripts/install_linux.sh there."
