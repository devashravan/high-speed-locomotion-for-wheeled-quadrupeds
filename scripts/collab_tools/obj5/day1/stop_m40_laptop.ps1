# stop the laptop skills run for m40 @7100 (m40 rejected): parents first, then the evaluator children
$procs = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine -like "*skills_laptop_m40*" -or $_.CommandLine -like "*qsL_m40_7100*" -or $_.CommandLine -like "*m40_7100*") }
$procs | Sort-Object ProcessId | ForEach-Object { "{0} {1}" -f $_.ProcessId, $_.Name }
foreach ($p in $procs) { taskkill /F /PID $p.ProcessId 2>&1 | Out-Null }
Start-Sleep 3
$left = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -like "*m40_7100*" }
"left: " + @($left).Count
