#!/usr/bin/env bash
# Local: wait for the GPU (e4), smoke test of the e5 settings (new: flat / unloaded flag), check that the flag is
# recorded and no masked-anchor pass runs, then launch e5.
cd "D:/inter iit/collab/tools"
bash -n d5_run_e5.sh && bash -n d5_run_e3.sh || { echo "syntax error"; exit 1; }
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
bash d5_run_e5.sh smoke > e5_smoke_out.txt 2>&1
cat e5_smoke_out.txt | cut -c1-300
grep -aq "d2smoke exit 0" e5_smoke_out.txt || { echo "SMOKE FAILED"; grep -a -B2 -A16 "Traceback" d5_smoke_e3.txt | tail -30; exit 1; }
grep -a "e_flat_frac\|anchor_frac\|anchor_dev\|anchor1\|masked" d5_smoke_e3.txt | cut -c1-175
grep -aq "e_flat_frac" d5_smoke_e3.txt || { echo "SMOKE: flat flag not recorded - not launching"; exit 1; }
KL=$(grep -a "^kl_ppo" d5_smoke_e3.txt | awk '{print $NF}')
python -c "import sys; sys.exit(0 if float('$KL') < 0.5 else 1)" || { echo "SMOKE: first actor updates too large (kl $KL) - not launching"; exit 1; }
bash d5_run_e5.sh
