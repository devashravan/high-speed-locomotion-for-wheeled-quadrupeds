Get-FileHash -Algorithm MD5 "D:\inter iit\collab\obj5\pk\m38_7296\final.pt", "D:\inter iit\collab\obj5\pk\m38_7296\deploy.yaml" | ForEach-Object { $_.Hash.ToLower() + "  " + $_.Path }
