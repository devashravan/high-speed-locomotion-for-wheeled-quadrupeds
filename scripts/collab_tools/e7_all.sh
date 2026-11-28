#!/usr/bin/env bash
# Local: run e7 = e6 @2000 continued with the WHEEL BOUND also limited to flat tiles with an unloaded robot (leg trims
# already are). On rough ground and under payload every hold target is then the unshifted, uncapped base d2g @1528.
# Why: e5 (flat-only trims) recovered obstacles only partly (47 of 54; base 50) and the cap-only wrapper's battery
# (86 / 82 / 87, obstacles 17 / 13 / 18) shows the wheel cap alone can cost obstacle cases. The motor-limit rule is
# gated on the sprint / dash (flat); on obstacles and pushes it is reported only. 10 warm-up + 100 actor updates.
cd "D:/inter iit/collab/tools"
export XT_E5_RUN=e7 XT_E5_FROM=e6/model_2000.pt XT_E5_ROFF=0.08,-0.10,0.02,-0.02 XT_E5_ITERS=110
export XT_D2_E_FLAT_WHEEL=1
bash d5_run_e5.sh smoke > e7_smoke_out.txt 2>&1
cat e7_smoke_out.txt | cut -c1-260
grep -aq "d2smoke exit 0" e7_smoke_out.txt || { echo "SMOKE FAILED"; grep -a -B2 -A16 "Traceback" d5_smoke_e3.txt | tail -30; exit 1; }
KL=$(grep -a "^kl_ppo" d5_smoke_e3.txt | awk '{print $NF}')
python -c "import sys; sys.exit(0 if float('$KL') < 0.5 else 1)" || { echo "SMOKE: first actor updates too large (kl $KL) - not launching"; exit 1; }
bash d5_run_e5.sh
