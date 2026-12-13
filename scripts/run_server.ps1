# 启动 CARLA 服务端（用户提供 ~20GB 包）
# 用法: powershell -File scripts/run_server.ps1 -CarlaRoot <CARLA根目录> [-Quality Low] [-RenderOffScreen]
param([Parameter(Mandatory=$true)][string]$CarlaRoot,
      [string]$Quality = "Low",
      [switch]$RenderOffScreen)

$ErrorActionPreference = 'Stop'
$exe = Join-Path $CarlaRoot "CarlaUE4.exe"
if (-not (Test-Path $exe)) {
    $exe = Join-Path (Join-Path $CarlaRoot "WindowsNoEditor") "CarlaUE4.exe"
}
if (-not (Test-Path $exe)) {
    Write-Error "未在 $CarlaRoot 下找到 CarlaUE4.exe"
}

$args = @("-$Quality")
if ($RenderOffScreen) {
    $args += @("-RenderOffScreen", "-carla-rpc-port=2000")
}
Write-Output "启动: $exe $($args -join ' ')"
Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory (Split-Path $exe)
Write-Output "CARLA 服务端已启动，等待就绪后运行 scripts/smoke_carla.py 验证连接"
