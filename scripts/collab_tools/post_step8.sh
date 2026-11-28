#!/usr/bin/env bash
# Local chain (28 Nov evening, base p2 @2160): TRACKING teacher "cm2" = p2 @2160 fed command + bump(command) in every
# history frame (pwrap cmap; bump trimmed at commands 5 / 5.5 after batch t1). No training.
#  1. speed + posture over commands 1-6.5 (msearch t2: id and cm2)                  -> tools/ms_t2.txt
#  2. build ckpt/pkg_ps_cm2; turning at commands 1 / 2 / 4 against p2 (y_mid)        -> tools/ym_cm2.txt
#  3. full check: posture 3 / 5 / 7 (+ delay, payload), sprint turn, battery x 3 + obstacle wheel gap
cd "D:/inter iit/collab/tools"
SPEC="cmap=1.5:0/2:0.10/2.5:0.22/3:0.57/3.5:0.63/4:0.49/4.5:0.31/5:0.12/5.5:0.10/6.2:0"
XT_MS_BASE=pkg_p2_2160_c70 XT_MS_CMDS='1 1.5 2 2.5 3 3.5 4 4.5 5 5.5 6 6.5' bash msearch.sh t2 "id@" "cm2@$SPEC" > post8_ms.txt 2>&1; tail -3 post8_ms.txt
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K mars_mkt.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_mkt.sh tools/mkt.sh && bash tools/mkt.sh cm2 pkg_p2_2160_c70 '$SPEC'" | tail -2
bash y_mid.sh cm2 p2_2160=pkg_p2_2160_c70 t_cm2=pkg_ps_cm2 > post8_ym.txt 2>&1; tail -14 post8_ym.txt
bash s_gate.sh t_cm2 pkg_ps_cm2 > post8_gate.txt 2>&1; tail -9 post8_gate.txt
echo POST_STEP8_DONE
