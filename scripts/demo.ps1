$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = if (Test-Path '.venv\Scripts\python.exe') { (Resolve-Path '.venv\Scripts\python.exe').Path } else { 'py' }
try { & $python -c 'import fastapi,uvicorn' 2>$null; if ($LASTEXITCODE -ne 0) { throw 'Missing Python dependencies' } }
catch { & $python -m pip install -r requirements.txt; if ($LASTEXITCODE -ne 0) { throw 'Python dependency setup failed.' } }
if (-not (Test-Path 'frontend\node_modules')) { npm --prefix frontend ci; if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency setup failed.' } }
$service = Start-Process -FilePath $python -ArgumentList @('scripts/serve.py') -WorkingDirectory $root -WindowStyle Hidden -PassThru
try {
  $ready = $false
  for ($i = 0; $i -lt 60; $i++) {
    try {
      Invoke-WebRequest 'http://127.0.0.1:5173' -TimeoutSec 2 | Out-Null
      Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/health' -TimeoutSec 2 | Out-Null
      $ready = $true; break
    } catch { Start-Sleep -Seconds 1 }
  }
  if (-not $ready) { throw 'Local services did not become ready within 60 seconds.' }
  Start-Process 'http://127.0.0.1:5173'
  Write-Host 'Content Check is running. Press Ctrl+C to stop.'
  while (-not $service.HasExited) { Start-Sleep -Seconds 2 }
} finally {
  if (-not $service.HasExited) { Stop-Process -Id $service.Id -Force }
}
