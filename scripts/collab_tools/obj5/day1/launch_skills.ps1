$bash = "C:\Program Files\Git\bin\bash.exe"
$p = Start-Process -FilePath $bash -ArgumentList '"D:/inter iit/collab/obj5/day1/skills_laptop.sh"' -WindowStyle Hidden -PassThru
"started pid $($p.Id)"
