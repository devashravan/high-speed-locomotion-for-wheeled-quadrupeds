#!/usr/bin/env bash
# Local: bash processes still running one of my chain scripts (after a Ctrl-C in the terminal). -> tools/orph.txt
cd "D:/inter iit/collab/tools"
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='bash.exe' or name='sleep.exe'\" | ForEach-Object { '{0} {1} {2}' -f \$_.ProcessId, \$_.ParentProcessId, \$_.CommandLine }" > orph.txt 2>&1
grep -ai "post_step9\|bm_chain\|p3_gate\|p3_all" orph.txt | cut -c1-220
echo "lines: $(wc -l < orph.txt)  ORPH_DONE"
