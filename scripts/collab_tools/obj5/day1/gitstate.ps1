$o = "D:\inter iit\collab\obj5\day1\gitstate.txt"
Set-Location "D:\inter iit\own-fast"
"### worktrees" | Out-File -Encoding utf8 $o
git worktree list 2>&1 | Out-File -Append -Encoding utf8 $o
"### branch" | Out-File -Append -Encoding utf8 $o
git branch -vv 2>&1 | Select-Object -First 15 | Out-File -Append -Encoding utf8 $o
"### status" | Out-File -Append -Encoding utf8 $o
git status --short 2>&1 | Select-Object -First 60 | Out-File -Append -Encoding utf8 $o
"### log" | Out-File -Append -Encoding utf8 $o
git log --oneline -8 2>&1 | Out-File -Append -Encoding utf8 $o
"### fetch" | Out-File -Append -Encoding utf8 $o
git fetch origin own-fast 2>&1 | Out-File -Append -Encoding utf8 $o
git rev-list --left-right --count "own-fast...origin/own-fast" 2>&1 | Out-File -Append -Encoding utf8 $o
"### top dirs" | Out-File -Append -Encoding utf8 $o
Get-ChildItem -Directory | Select-Object -ExpandProperty Name | Out-File -Append -Encoding utf8 $o
Get-ChildItem "runs" -Directory | Sort-Object LastWriteTime | Select-Object -Last 12 -ExpandProperty Name | Out-File -Append -Encoding utf8 $o
"### tools" | Out-File -Append -Encoding utf8 $o
Get-ChildItem "D:\inter iit\collab\tools" -Filter "own_fast*" | Select-Object -ExpandProperty Name | Out-File -Append -Encoding utf8 $o
