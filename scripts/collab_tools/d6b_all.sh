#!/usr/bin/env bash
# Local: smoke test of the d6b settings, then the real launch only if the smoke run exits 0.
cd "D:/inter iit/collab/tools"
bash -n d5_run_d6a.sh && bash -n d5_run_d6b.sh || { echo "syntax error"; exit 1; }
bash d5_run_d6b.sh smoke > d6b_smoke_out.txt 2>&1
grep -a "exit\|Traceback\|Error\|d6_share\|d6_scrub_mps" d6b_smoke_out.txt | cut -c1-170
grep -aq "d2smoke exit 0" d6b_smoke_out.txt || { echo "SMOKE FAILED"; tail -20 d5_smoke_d6a.txt; exit 1; }
bash d5_run_d6b.sh
