#!/usr/bin/env bash
# Local chain (28 Nov ~20:00 Mars time; replaces post_step9.sh + bm_chain.sh, whose wait loops hung on my old tmux
# session claude_tb). NO training. Base p2 @2160.
# A. Mirrored braking (review meet: "For braking, flip the existing curve for now"; so far braking = 38.71 plateau):
#    1. opt-in switch XT_LEG_BRAKE=mirror in MY evaluator's actuator model (tools/patch_brake.py)
#    2. 12-seed dash + posture + duty with mirrored braking                         -> tools/ps_bm.txt, bm_dash.txt
#    3. physics-rate audit, plateau and mirrored                                    -> tools/s3_bmp.txt, s3_bmm.txt
#    4. battery x 3 + obstacle wheel gap with mirrored braking                      -> tools/d12_p2_bm.txt, bm_battery.txt
# B. Less-flight probes, sprint only (speed plan step 3, Codex 173), plateau braking as before:
#    h10 / h20 = height command -10 / -20 mm, reach = knees +0.02, thighs -0.01 rad -> tools/ps_r1.txt, s3_r1.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|d5|ey|ym)"'
waitfree() { for i in $(seq 1 240); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile patch_brake.py s3_sub.py pwrap.py || exit 1
waitfree
scp -q $K patch_brake.py mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && ~/venvs/dhav/bin/python tools/patch_brake.py rith/scripts/_actuator.py && grep -c "_XT_BRAKE_MIRROR" rith/scripts/_actuator.py' || { echo "BM patch failed"; exit 1; }
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh bm id@\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_bm.txt" > ps_bm.txt 2>&1
python ps_table.py ps_bm.txt | tee bm_dash.txt
bash s3_sub.sh bmp p2_plateau=pkg_p2_2160_c70
XT_LEG_BRAKE=mirror bash s3_sub.sh bmm p2_mirror=pkg_p2_2160_c70
echo "A1-3 done"
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_d12 -c \$PWD \"XT_LEG_BRAKE=mirror bash tools/d12_noisy.sh p2_bm \$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt > speed/d12_p2_bm.log 2>&1\"" || exit 1
sleep 60; waitfree
bash gate_chain.sh fetch p2_bm > bm_battery.txt 2>&1; cat bm_battery.txt
bash mars_cmd.sh 'grep -ac "XT_LEG_BRAKE=mirror" claude_stab/speed/d12_p2_bm.log'
echo "A4 done"
G="gate=5:6"
XT_PS_BASE=pkg_p2_2160_c70 bash psearch.sh r1 "id@" "h10@$G,ph=-0.01" "h20@$G,ph=-0.02" "reach@$G,fc=0.02,rc=0.02,ft=-0.01,rt=-0.01" > post9_ps.txt 2>&1; tail -8 post9_ps.txt
scp -q $K mars_mkt.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_mkt.sh tools/mkt.sh && bash tools/mkt.sh r1h10 pkg_p2_2160_c70 '$G,ph=-0.01' && bash tools/mkt.sh r1h20 pkg_p2_2160_c70 '$G,ph=-0.02' && bash tools/mkt.sh r1reach pkg_p2_2160_c70 '$G,fc=0.02,rc=0.02,ft=-0.01,rt=-0.01'" | tail -3
bash s3_sub.sh r1 p2_2160=pkg_p2_2160_c70 h10=pkg_ps_r1h10 h20=pkg_ps_r1h20 reach=pkg_ps_r1reach
echo CHAIN3_DONE
