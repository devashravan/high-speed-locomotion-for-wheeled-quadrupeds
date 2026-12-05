Get-Content -Raw "D:\inter iit\collab\obj5\day1\status_m40.sh" | ssh -o ConnectTimeout=20 -T -i C:\Users\acer\.ssh\mars_claude mars@10.61.0.192 "tr -d '\r' | bash -s" 2>&1 | Out-File -Encoding utf8 "D:\inter iit\collab\obj5\day1\status_m40.txt"
"STATUS_DONE" | Out-File -Append -Encoding utf8 "D:\inter iit\collab\obj5\day1\status_m40.txt"
