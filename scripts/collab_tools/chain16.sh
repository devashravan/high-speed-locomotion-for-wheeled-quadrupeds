#!/usr/bin/env bash
# Local chain (29 Nov, speed plan stage 1f follow-up; NO training). The deeper knee fold in swing is the first probe
# with a dose response (0.03 rad: 6.080 / 6.094, 0.06 rad: 6.100 / 6.150; p2 6.051 / 6.023) but the dash wheel
# distance is 2-3 mm under p2's 283.6 and pitch is -2.1 / -2.2. Larger doses, and front-only against rear-only:
#   kf9 / kf12   = all four legs 0.09 / 0.12 rad
#   ff6 / ff12   = front legs only 0.06 / 0.12        fr6 / fr12 = rear legs only 0.06 / 0.12
#  -> tools/ps_s1c.txt, s1c_dash.txt ; then the physics-step audit of p2, kf6 and the two strongest -> tools/s3_kf.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap_test.py || exit 1
bash mars_cmd.sh 'cd claude_stab; P=$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt; export CUDA_VISIBLE_DEVICES=-1; ok=1; for s in "kf=0.09" "kff=0.06,kfr=0" "kff=0,kfr=0.12"; do ~/venvs/dhav/bin/python tools/pwrap_test.py $P /tmp/claude_pw6.pt "$s" 2>&1 | tail -1 | grep -q "^saved" || { ok=0; echo "BUILD FAILED for $s"; ~/venvs/dhav/bin/python tools/pwrap_test.py $P /tmp/claude_pw6.pt "$s" 2>&1 | tail -6; }; done; rm -f /tmp/claude_pw6.pt; [ $ok = 1 ] && echo BUILD_OK' | tee s1c_build.txt
grep -q BUILD_OK s1c_build.txt || { echo "wrapper build failed - stopping"; exit 1; }
scp -q $K mars_psearch.sh mars_mkt.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && mv tools/mars_mkt.sh tools/mkt.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh s1c kf9@kf=0.09 kf12@kf=0.12 ff6@kff=0.06,kfr=0 ff12@kff=0.12,kfr=0 fr6@kff=0,kfr=0.06 fr12@kff=0,kfr=0.12\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_s1c.txt" > ps_s1c.txt 2>&1
python ps_table.py ps_s1c.txt | tee s1c_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_s1c.txt | head -3
bash mars_cmd.sh "cd claude_stab && bash tools/mkt.sh kf6 pkg_p2_2160_c70 'kf=0.06' && bash tools/mkt.sh kf12 pkg_p2_2160_c70 'kf=0.12'" | tail -1
bash s3_sub.sh kf p2=pkg_p2_2160_c70 kf6=pkg_ps_kf6 kf12=pkg_ps_kf12
grep -a "^== \|   [FR] calf  \|   [FR] thigh \|limb cycle\|all four\|^   [FR]: stride\|knee makes" s3_kf.txt | cut -c1-190
echo CHAIN16_DONE
