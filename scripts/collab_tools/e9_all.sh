#!/usr/bin/env bash
# Local: run e9 = e8 @2099 continued with the turning and BC-free rows held to the unshifted base at weight 1.0
# (was 0.2). Why (tools/ey_e8.txt, tools/ey_cap.txt): in a sprint turn (commands 6 / 7 with yaw 0.5) the base yaws
# 0.32 / 0.27 rad/s, the cap-only wrapper 0.33 / 0.27 (so the wheel cap is not the cause), e2 (rear trims everywhere)
# 0.23 / 0.18, e6 0.26 / 0.19, e8 (trims on straight commands only, 90 updates) 0.28 / 0.20: the trims' posture is
# what costs yaw, and e8 has not yet fully let go of it in turns. 10 warm-up + 140 actor updates.
cd "D:/inter iit/collab/tools"
export XT_E5_RUN=e9 XT_E5_FROM=e8/model_2099.pt XT_E5_ROFF=0.08,-0.10,0.02,-0.02 XT_E5_ITERS=150
export XT_D2_E_ROFF_STRAIGHT=1 XT_E3_WFREE=1.0 XT_E3_WTURN=1.0
bash d5_run_e5.sh smoke > e9_smoke_out.txt 2>&1
cat e9_smoke_out.txt | cut -c1-260
grep -aq "d2smoke exit 0" e9_smoke_out.txt || { echo "SMOKE FAILED"; grep -a -B2 -A16 "Traceback" d5_smoke_e3.txt | tail -30; exit 1; }
KL=$(grep -a "^kl_ppo" d5_smoke_e3.txt | awk '{print $NF}')
python -c "import sys; sys.exit(0 if float('$KL') < 0.5 else 1)" || { echo "SMOKE: first actor updates too large (kl $KL) - not launching"; exit 1; }
bash d5_run_e5.sh
