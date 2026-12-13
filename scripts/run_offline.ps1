# Run from any working directory after installing the project venv.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $vpy = Join-Path (Get-Location) '.venv\Scripts\python.exe'
    & $vpy -m carroute.train.square
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
    & $vpy -m scripts.check_square --directory artifacts/square
    if ($LASTEXITCODE -ne 0) { throw 'Validation failed' }
} finally {
    Pop-Location
}
