#!/usr/bin/env bash
# Local chain (29 Nov, FINAL SPEED PLAN stage 1, second half; NO training). Probes 1e and 1f on p2 @2160, each alone,
# 12 paired seeds at 0 / 30 ms, plateau braking, straight sprint only:
#   kf3 / kf6 = 1f knee folded 0.03 / 0.06 rad more while the thigh swings forward
#   rq2 / rq4 = 1e rear knee target +0.02 / +0.04 rad during the reach before landing, thigh compensated
# PASS = mean peak >= 6.08 with every p2 gate.   -> tools/ps_s1b.txt, s1b_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap_test.py || exit 1
bash mars_cmd.sh 'cd claude_stab; P=$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt; export CUDA_VISIBLE_DEVICES=-1; ok=1; for s in "kf=0.03" "rq=0.04" "kf=0.03,rq=0.04"; do ~/venvs/dhav/bin/python tools/pwrap_test.py $P /tmp/claude_pw5.pt "$s" 2>&1 | tail -1 | grep -q "^saved" || { ok=0; echo "BUILD FAILED for $s"; ~/venvs/dhav/bin/python tools/pwrap_test.py $P /tmp/claude_pw5.pt "$s" 2>&1 | tail -6; }; done; ~/venvs/dhav/bin/python -c "
import torch
a = torch.jit.load(\"$P\"); b = torch.jit.load(\"/tmp/claude_pw5.pt\")
x = torch.randn(8, 360) * 0.1
print(\"off the sprint gate, max |wrapped - base|:\", float((a(x) - b(x)).abs().max()))
x[:, 15] = 7.0; x[:, 16] = 0.0; x[:, 17] = 0.0; x[:, 233] = 1.9; x[:, 237] = 1.9; x[:, 241] = 1.9; x[:, 245] = 1.9
x[:, 231] = -0.3; x[:, 240] = 0.4
print(\"on the sprint gate,  max |wrapped - base|:\", float((a(x) - b(x)).abs().max()))
" 2>&1 | tail -2; rm -f /tmp/claude_pw5.pt; [ $ok = 1 ] && echo BUILD_OK' | tee s1b_build.txt
grep -q BUILD_OK s1b_build.txt || { echo "wrapper build failed - stopping"; exit 1; }
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh s1b id@ kf3@kf=0.03 kf6@kf=0.06 rq2@rq=0.02 rq4@rq=0.04\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_s1b.txt" > ps_s1b.txt 2>&1
python ps_table.py ps_s1b.txt | tee s1b_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_s1b.txt | head -3
echo CHAIN15_DONE
