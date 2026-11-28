#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; for L in b1d_1076 2026-11-27_14-20-03_c1p1_1180 2026-11-27_14-20-03_c1p1_1185; do echo "##### $L"; ~/venvs/dhav/bin/python tools/c_diag.py speed/c1p_$L 2>&1 | grep -v "^=== [RVULF]" | head -60; done' > c1p_diag.txt 2>&1
cat c1p_diag.txt
