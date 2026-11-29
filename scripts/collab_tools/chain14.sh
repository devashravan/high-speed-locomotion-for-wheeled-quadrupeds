#!/usr/bin/env bash
# Local chain (29 Nov, FINAL SPEED PLAN stage 1; NO training; plans/speed_final_plan.md). Probes 1a-1d on p2 @2160,
# each alone, 12 paired seeds at 0 / 30 ms, plateau braking, straight sprint only (rules from Codex 180):
#   ua10 / ua20 = 1a thigh swing un-braking, 10 % / 20 % toward zero torque (max 0.03 rad)
#   rl20 / rl40 = 1b rear-leg timing, 20 % / 40 % of the previous action on rear thigh + knee
#   yt2         = 1c wheel trim against yaw rate
#   fhin / fhout = 1d front hips 0.02 rad in / out (front-wheel camber; track floor 374 mm must hold)
# PASS = mean peak >= 6.08 with every p2 gate.   -> tools/ps_s1.txt, s1_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap_test.py || exit 1
bash mars_cmd.sh 'cd claude_stab; P=$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt; export CUDA_VISIBLE_DEVICES=-1; ok=1; for s in "ua=0.1" "rl=0.2" "yt=2" "ua=0.1,rl=0.2,yt=2"; do ~/venvs/dhav/bin/python tools/pwrap_test.py $P /tmp/claude_pw4.pt "$s" 2>&1 | tail -1 | grep -q "^saved" || { ok=0; echo "BUILD FAILED for $s"; ~/venvs/dhav/bin/python tools/pwrap_test.py $P /tmp/claude_pw4.pt "$s" 2>&1 | tail -6; }; done; ~/venvs/dhav/bin/python -c "
import torch
a = torch.jit.load(\"$P\"); b = torch.jit.load(\"/tmp/claude_pw4.pt\")
x = torch.randn(8, 360) * 0.1
print(\"off the sprint gate, max |wrapped - base|:\", float((a(x) - b(x)).abs().max()))
x[:, 15] = 7.0; x[:, 16] = 0.0; x[:, 17] = 0.0; x[:, 233] = 1.9; x[:, 237] = 1.9; x[:, 241] = 1.9; x[:, 245] = 1.9
print(\"on the sprint gate,  max |wrapped - base|:\", float((a(x) - b(x)).abs().max()))
" 2>&1 | tail -2; rm -f /tmp/claude_pw4.pt; [ $ok = 1 ] && echo BUILD_OK' | tee s1_build.txt
grep -q BUILD_OK s1_build.txt || { echo "wrapper build failed - stopping"; exit 1; }
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
G="gate=5:6"
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh s1 id@ ua10@ua=0.1 ua20@ua=0.2 rl20@rl=0.2 rl40@rl=0.4 yt2@yt=2 fhin@$G,fh=-0.02 fhout@$G,fh=0.02\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_s1.txt" > ps_s1.txt 2>&1
python ps_table.py ps_s1.txt | tee s1_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_s1.txt | head -3
echo CHAIN14_DONE
