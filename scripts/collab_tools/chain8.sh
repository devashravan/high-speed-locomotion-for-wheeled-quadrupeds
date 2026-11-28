#!/usr/bin/env bash
# Local chain (28 Nov night, NO training; plan clause S2 "one more shape"). 36 seeds per delay, MIRRORED braking,
# p2 @2160. Result so far (kc3_dash.txt): delayed self-collisions of 36: none 16, front cap 0.9 / 0.8 = 8 / 7,
# Codex's guard at front cap 0.9 / 0.7 / 0.5 = 8 / 4 / 3. New: the guard's cap shrinks with the front knee's observed
# extension speed (pgk rad per rad/s), and the knee damper on the FRONT (it was only ever tried on the rear).
#   g70k3 / g70k5 = guard 0.7 with pgk 0.03 / 0.05      g50k3 = guard 0.5, pgk 0.03      g90k5 = guard 0.9, pgk 0.05
#   kvf2 = front knee damper kv 2 from calf angle -1.9 (rear off)                      g50 = repeat, as the reference
#  1. wrapper build test on Mars (new code)   2. dashes -> tools/ps_kc4.txt, kc4_dash.txt
#  3. obstacle group, six seeds, mirrored, for p2 / g50 / g70 and the two best-looking new ones is a separate chain
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
V="g50@pgf=0.5 g70k3@pgf=0.7,pgk=0.03 g70k5@pgf=0.7,pgk=0.05 g50k3@pgf=0.5,pgk=0.03 g90k5@pgf=0.9,pgk=0.05 kvf2@kv=2,thf=-1.9,thr=0"
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap_test.py || exit 1
bash mars_cmd.sh 'cd claude_stab; CUDA_VISIBLE_DEVICES=-1 ~/venvs/dhav/bin/python tools/pwrap_test.py $PWD/ckpt/pkg_p2_2160_c70/model_jit.pt /tmp/claude_pw3.pt "pgf=0.7,pgk=0.05" 2>&1 | tail -1 | grep -q "^saved" && echo BUILD_OK; rm -f /tmp/claude_pw3.pt' | grep -q BUILD_OK || { echo "wrapper build failed"; exit 1; }
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_D1_NSEED=36 XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh kc4 $V\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_kc4.txt" > ps_kc4.txt 2>&1
echo "MIRRORED, 36 seeds"; python ps_table.py ps_kc4.txt | tee kc4_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_kc4.txt | head -3
echo CHAIN8_DONE
