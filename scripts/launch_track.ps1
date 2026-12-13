$ErrorActionPreference = 'SilentlyContinue'
$dir = "C:\Users\Administrator\Downloads\CarRoute\carla_0.9.15\WindowsNoEditor"
$engine = "$dir\CarlaUE4\Binaries\Win64\CarlaUE4-Win64-Shipping.exe"
$trackfile = "C:\Users\Administrator\Downloads\CarRoute\engine_track_windowed.txt"

# clean slate
Get-Process | Where-Object { $_.ProcessName -like '*Carla*' } | Stop-Process -Force
Start-Sleep -Seconds 2
Remove-Item $trackfile -ErrorAction SilentlyContinue

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $engine
$psi.Arguments = '-carla-rpc-port=2000 -quality-level=Low -nosound -windowed -ResX=960 -ResY=540'
$psi.WorkingDirectory = $dir
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true

$p = New-Object System.Diagnostics.Process
$p.StartInfo = $psi
try { $null = $p.Start() } catch { "LAUNCH FAILED: $_" | Out-File $trackfile -Encoding utf8; exit 1 }

$start = Get-Date
"START pid=$($p.Id) at $($start.ToString('HH:mm:ss'))" | Out-File $trackfile -Encoding utf8

# drain output on background threads to avoid buffer deadlock
$outTask = $p.StandardOutput.ReadToEndAsync()
$errTask = $p.StandardError.ReadToEndAsync()

$p.WaitForExit()
$dur = (Get-Date) - $start
"EXIT pid=$($p.Id) code=$($p.ExitCode) after=$($dur.TotalMinutes.ToString('F1'))min ($($dur.TotalSeconds.ToString('F0'))s)" | Out-File $trackfile -Append -Encoding utf8

$out = $outTask.Result
$err = $errTask.Result
"STDOUT_CHARS=$($out.Length)" | Out-File $trackfile -Append -Encoding utf8
if ($out.Length -gt 0) { "STDOUT:" | Out-File $trackfile -Append -Encoding utf8; $out | Out-File $trackfile -Append -Encoding utf8 }
"STDERR_CHARS=$($err.Length)" | Out-File $trackfile -Append -Encoding utf8
if ($err.Length -gt 0) { "STDERR:" | Out-File $trackfile -Append -Encoding utf8; $err | Out-File $trackfile -Append -Encoding utf8 }
"DONE" | Out-File $trackfile -Append -Encoding utf8
