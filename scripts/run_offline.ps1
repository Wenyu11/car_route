# 离线全流程：采集示范 -> BC -> RL -> 评估（无需 CARLA）
$ErrorActionPreference = 'Stop'
$vpy = "C:\Users\Administrator\Downloads\CarRoute\.venv\Scripts\python.exe"
Set-Location "C:\Users\Administrator\Downloads\CarRoute"

Write-Output "=== 1) collect demos ==="
& $vpy -m carroute.expert.collect_demo --config configs/scenario.yaml
Write-Output "=== 2) BC ==="
& $vpy -m carroute.train.bc --config configs/bc.yaml
Write-Output "=== 3) RL (PPO, BC warmstart) ==="
& $vpy -m carroute.train.rl --config configs/rl.yaml
Write-Output "=== 4) eval ==="
& $vpy -m carroute.train.eval --config configs/eval.yaml
