param([string]$Script, [string]$Out)
Get-Content -Raw $Script | ssh -o ConnectTimeout=20 -T -i C:\Users\acer\.ssh\mars_claude mars@10.61.0.192 "tr -d '\r' | bash -s" 2>&1 | Out-File -Encoding utf8 $Out
"MARS_RUN_DONE" | Out-File -Append -Encoding utf8 $Out
