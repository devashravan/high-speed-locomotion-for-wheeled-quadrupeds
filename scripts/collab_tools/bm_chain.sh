#!/usr/bin/env bash
# Local chain (28 Nov night; the team lead: "have you taken care of this point?" = review meet "For braking, flip the existing
# curve for now"). Until now every run let the leg motors BRAKE at the 38.71 plateau at any speed. NO training.
# Waits for post_step9.sh, then:
#  1. patch MY evaluator's actuator model with the opt-in switch XT_LEG_BRAKE=mirror (tools/patch_brake.py)
#  2. p2 @2160 with mirrored braking: 12-seed dash + posture + duty                          -> tools/ps_bm.txt
#  3. physics-rate audit, plateau and mirrored side by side                                  -> tools/s3_bmp.txt, s3_bmm.txt
#  4. battery x 3 + obstacle wheel gap with mirrored braking                                 -> tools/d12_p2_bm.txt
cd "D:/inter iit/collab/tools"
for i in $(seq 1 480); do grep -qa "POST_STEP9_DONE\|S3_DONE" s3_r1.txt 2>/dev/null && break; sleep 30; done
sleep 45
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux ls 2>/dev/null | grep -q "^claude_"' || break; sleep 30; done
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile patch_brake.py || exit 1
scp -q $K patch_brake.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab && ~/venvs/dhav/bin/python tools/patch_brake.py rith/scripts/_actuator.py && grep -c "_XT_BRAKE_MIRROR" rith/scripts/_actuator.py' || { echo "BM patch failed"; exit 1; }
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh bm id@\"" || exit 1
sleep 45
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_ps 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/ps_bm.txt" > ps_bm.txt 2>&1
python ps_table.py ps_bm.txt | tee bm_dash.txt
bash s3_sub.sh bmp p2_plateau=pkg_p2_2160_c70
XT_LEG_BRAKE=mirror bash s3_sub.sh bmm p2_mirror=pkg_p2_2160_c70
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_d12 -c \$PWD \"XT_LEG_BRAKE=mirror bash tools/d12_noisy.sh p2_bm \$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt > speed/d12_p2_bm.log 2>&1\"" || exit 1
sleep 60
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch p2_bm > bm_battery.txt 2>&1; cat bm_battery.txt
echo BM_CHAIN_DONE
