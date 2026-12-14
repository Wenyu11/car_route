[CmdletBinding()]
param(
    [string]$Workspace = (Join-Path $env:LOCALAPPDATA 'CarRoute\Studio'),
    [ValidateRange(1,65535)][int]$Port = 8767,
    [ValidateRange(1,65535)][int]$CarlaPort = 2190,
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
$workspacePath = [System.IO.Path]::GetFullPath($Workspace)
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.\.venv-carla916\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        throw 'Prepare .venv-carla916 first. See docs/studio.md.'
    }
    if ($Rebuild -or -not (Test-Path -LiteralPath 'studio/dist/index.html')) {
        & npm.cmd --prefix studio run build
        if ($LASTEXITCODE -ne 0) { throw 'Studio build failed. See docs/studio.md.' }
    }
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port is already in use. Check the running workspace or choose -Port."
    }
    Write-Output "CarRoute Studio  http://127.0.0.1:$Port/"
    Write-Output "Workspace  $workspacePath"
    $options = @('studio', '--config', 'configs/four_wheel.yaml', '--sim', '60',
        '--port', $Port, '--carla-port', $CarlaPort, '--out', $workspacePath)
    $example = 'reports/carla-0.9.16/four-wheel/4ws-town10.json'
    if (Test-Path -LiteralPath $example) {
        $options += @('--report', $example)
    } else {
        Write-Warning 'Optional CARLA playback missing. Training and evaluation remain available.'
    }
    & $python -m carroute @options
    if ($LASTEXITCODE -ne 0) { throw 'CarRoute Studio stopped with an error.' }
} finally {
    Pop-Location
}
