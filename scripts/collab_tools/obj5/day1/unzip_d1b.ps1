$dst = "D:\inter iit\collab\obj5\pk\d1b_zip"
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
New-Item -ItemType Directory $dst | Out-Null
Expand-Archive -Path "C:\Users\acer\Desktop\d1b.zip" -DestinationPath $dst
Get-ChildItem -Recurse $dst | ForEach-Object { "{0,10} {1}" -f $_.Length, $_.FullName.Substring($dst.Length) } | Out-File -Encoding utf8 "D:\inter iit\collab\obj5\day1\d1b_list.txt"
Get-ChildItem -Recurse $dst -Include *.pt, *.yaml | Get-FileHash -Algorithm MD5 | ForEach-Object { $_.Hash.ToLower() + "  " + $_.Path } | Out-File -Append -Encoding utf8 "D:\inter iit\collab\obj5\day1\d1b_list.txt"
