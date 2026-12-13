# 安装 CARLA 0.9.15 客户端 wheel 到 .venv
# 用法: powershell -File scripts/install_carla.ps1 -Wheel <本地路径或可达URL>
param([Parameter(Mandatory=$true)][string]$Wheel)

$ErrorActionPreference = 'Stop'
$vpy = "C:\Users\Administrator\Downloads\CarRoute\.venv\Scripts\python.exe"

if ($Wheel -match '^https?://') {
    Write-Output "安装远程 wheel: $Wheel"
    & $vpy -m pip install $Wheel
} elseif (Test-Path $Wheel) {
    Write-Output "安装本地 wheel: $Wheel"
    & $vpy -m pip install $Wheel
} else {
    Write-Error "请提供 CARLA 0.9.15 cp39 win_amd64 wheel 的本地路径或可达 URL（当前网络无法直连 carla 官方源）"
}

Write-Output "=== 验证 ==="
& $vpy -c "import carla; print('carla', carla.__version__)"
