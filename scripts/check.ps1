[CmdletBinding()]
param([string]$Python = '.\.venv-carla916\Scripts\python.exe', [switch]$Browser, [switch]$Ppo, [switch]$Deploy)

$ErrorActionPreference = 'Stop'
function Invoke-CarRouteCheck {
    param([string]$Program, [string[]]$Arguments)
    Write-Host ">>> $Program $($Arguments -join ' ')"
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Check failed with exit code $LASTEXITCODE" }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    Invoke-CarRouteCheck $Python @('-m', 'ruff', 'check', 'carroute', 'tests')
    Invoke-CarRouteCheck 'npm.cmd' @('--prefix', 'studio', 'run', 'check')
    # FastAPI mounts studio/dist even for its in-process tests.
    Invoke-CarRouteCheck 'npm.cmd' @('--prefix', 'studio', 'run', 'build')
    Invoke-CarRouteCheck $Python @('-m', 'tests.run_all')
    Invoke-CarRouteCheck $Python @('-m', 'unittest', 'tests.test_studio_api', 'tests.test_studio_flow', 'tests.test_acceptance', 'tests.test_v2')
    if ($Deploy) {
        Invoke-CarRouteCheck $Python @('-c', 'import onnx, onnxruntime')
        Invoke-CarRouteCheck $Python @('-m', 'unittest', 'tests.test_deploy')
    }
    if ($Ppo) {
        $previous = $env:STUDIO_TEST_EXPORT
        try {
            if ($Deploy) { $env:STUDIO_TEST_EXPORT = '1' }
            Invoke-CarRouteCheck $Python @('-m', 'tests.studio_browser', '--pipeline')
        } finally {
            $env:STUDIO_TEST_EXPORT = $previous
        }
    }
    if ($Browser) {
        Invoke-CarRouteCheck $Python @('-m', 'tests.studio_browser')
        Invoke-CarRouteCheck $Python @('-m', 'tests.studio_browser', '--profiles')
        Invoke-CarRouteCheck $Python @('-m', 'tests.studio_browser', '--recipe', 'configs/examples/4900-short-fit.json', '--verify-release')
    }
} finally {
    Pop-Location
}
