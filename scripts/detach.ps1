# Launch a bash script fully detached from the calling console/session (survives the terminal closing).
# Records the PID in runs/pids/<script-name>.pid so the job can be stopped by PID later.
param([string]$Script)
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
$cmd = "`"$bash`" --login -c `"bash '$Script'`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
$name = [System.IO.Path]::GetFileNameWithoutExtension($Script)
Set-Content -Path (Join-Path $root "runs\pids\$name.pid") -Value $r.ProcessId
Write-Output "pid=$($r.ProcessId) rc=$($r.ReturnValue)"
