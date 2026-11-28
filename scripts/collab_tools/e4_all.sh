#!/usr/bin/env bash
# Local: smoke test of the e4 settings, then the real launch only if the smoke run exits 0 with a sane first update.
cd "D:/inter iit/collab/tools"
bash -n d5_run_e4.sh && bash -n d5_run_e3.sh || { echo "syntax error"; exit 1; }
bash d5_run_e4.sh smoke > e4_smoke_out.txt 2>&1
cat e4_smoke_out.txt | cut -c1-300
grep -aq "d2smoke exit 0" e4_smoke_out.txt || { echo "SMOKE FAILED"; tail -20 d5_smoke_e3.txt; exit 1; }
KL=$(grep -a "^kl_ppo" d5_smoke_e3.txt | awk '{print $NF}')
python -c "import sys; sys.exit(0 if float('$KL') < 0.5 else 1)" || { echo "SMOKE: first actor updates too large (kl $KL) - not launching"; exit 1; }
bash d5_run_e4.sh
