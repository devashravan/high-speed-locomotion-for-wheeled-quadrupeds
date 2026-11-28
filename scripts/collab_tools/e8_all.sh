#!/usr/bin/env bash
# Local: run e8 = e6 @2000 continued with the leg trims limited to STRAIGHT commands as well as flat / unloaded rows.
# Why: the full D screen of e6 @2000 (tools/d5_full_e6.txt) shows the yaw reached in a sprint turn fell: command
# (6, 0, +-0.5): 0.26 rad/s against the base's 0.32 - the trims were gated on the forward command only, so they were
# also on in fast turns. With this gate fast turns hold to the unshifted base again. 10 warm-up + 90 actor updates.
cd "D:/inter iit/collab/tools"
export XT_E5_RUN=e8 XT_E5_FROM=e6/model_2000.pt XT_E5_ROFF=0.08,-0.10,0.02,-0.02 XT_E5_ITERS=100
export XT_D2_E_ROFF_STRAIGHT=1
bash d5_run_e5.sh smoke > e8_smoke_out.txt 2>&1
cat e8_smoke_out.txt | cut -c1-260
grep -aq "d2smoke exit 0" e8_smoke_out.txt || { echo "SMOKE FAILED"; grep -a -B2 -A16 "Traceback" d5_smoke_e3.txt | tail -30; exit 1; }
KL=$(grep -a "^kl_ppo" d5_smoke_e3.txt | awk '{print $NF}')
python -c "import sys; sys.exit(0 if float('$KL') < 0.5 else 1)" || { echo "SMOKE: first actor updates too large (kl $KL) - not launching"; exit 1; }
bash d5_run_e5.sh
