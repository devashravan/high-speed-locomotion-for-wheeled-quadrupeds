# Lists local bash / ssh processes with their command lines (to find chains that survived a Ctrl-C).
Get-CimInstance Win32_Process -Filter "Name='bash.exe' OR Name='ssh.exe'" |
  Where-Object { $_.CommandLine -match 'chain|gate|y_mid|brake|e_screen|ub_|mars_cmd|ssh' } |
  ForEach-Object { "{0,7} {1,7} {2}" -f $_.ProcessId, $_.ParentProcessId, $_.CommandLine.Substring(0, [Math]::Min(120, $_.CommandLine.Length)) }
