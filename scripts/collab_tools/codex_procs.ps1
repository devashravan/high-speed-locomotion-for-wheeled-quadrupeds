# Read-only: Codex helper processes on this laptop (the companion keeps one shared app-server alive; it is holding a
# login token from before the account was switched).
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'codex' -and $_.Name -notmatch 'powershell|pwsh' } |
  ForEach-Object { "{0,7}  parent {1,7}  {2,-12} started {3}  {4}" -f $_.ProcessId, $_.ParentProcessId, $_.Name, $_.CreationDate, ($_.CommandLine.Substring(0, [Math]::Min(170, $_.CommandLine.Length))) }
