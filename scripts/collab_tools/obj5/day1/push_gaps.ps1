$k = "C:\Users\acer\.ssh\mars_claude"
$m = "mars@10.61.0.192"
scp -q -i $k "D:\inter iit\collab\obj5\day1\d1b_check.sh" "${m}:claude_stab/obj5/day1/d1b_check.sh"
& "D:\inter iit\collab\obj5\day1\mars_run.ps1" -Script "D:\inter iit\collab\obj5\day1\q2.sh" -Out "D:\inter iit\collab\obj5\day1\q2.txt"
