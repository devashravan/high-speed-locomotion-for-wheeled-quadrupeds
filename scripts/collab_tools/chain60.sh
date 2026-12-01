#!/usr/bin/env bash
# Local chain (29 Nov night, NO training): LAUNCH DIP bench on m1 @2460, third step. p15_dash.txt: the front-support
# pitch feedback brings the dip from 4.2 to 3.6 / 3.5 / 3.5 deg (gains 2 / 3.5 / 5) and costs nothing at no delay
# (6.50 / 6.49 / 6.47), but it also acts during the sprint and with 30 ms delay it costs speed (6.31 / 6.12 / 5.96) and
# wheel distance (185 / 175 / 177, 6 contacts at gain 3.5). New pwrap key wo=lo:hi: the feedback fades out as the wheels
# spin up, so it acts in the first push from rest only.
#   a gain 2, out 8:16    b gain 3.5, out 8:16    c gain 5, out 8:16    d gain 3.5, out 15:25    e gain 5, out 15:25
#   dash screen 12 seeds                                              -> tools/ps_p16.txt, p16_dash.txt
#   posture at 3 / 5 / 7, delay and the two 10 kg cases, for b and d   -> tools/p1_launch2.txt
# Starts after chain59 (its posture part).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 360); do grep -qa " k5 " p1_launch.txt 2>/dev/null && break; sleep 20; done
sleep 20; waitfree
python -c "import ast,sys; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
B=pkg_m1_2460_c70; G="gate=5:6,dead=0.0175,emax=0.06"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; bash tools/mkt.sh tlb $B '$G,kpf=3.5,wo=8:16' > /tmp/claude_mkt.txt 2>&1; bash tools/mkt.sh tld $B '$G,kpf=3.5,wo=15:25' >> /tmp/claude_mkt.txt 2>&1; grep -c 'saved' /tmp/claude_mkt.txt; grep -a 'Error\|Traceback' /tmp/claude_mkt.txt | head -3; ls ckpt/pkg_ps_tlb/model_jit.pt ckpt/pkg_ps_tld/model_jit.pt && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=$B bash tools/psearch.sh p16 a@$G,kpf=2,wo=8:16 b@$G,kpf=3.5,wo=8:16 c@$G,kpf=5,wo=8:16 d@$G,kpf=3.5,wo=15:25 e@$G,kpf=5,wo=15:25\"" || { echo "launch batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p16.txt" > ps_p16.txt 2>&1
python ps_table.py ps_p16.txt | tee p16_dash.txt
grep -a "PS_FAIL\|Traceback" ps_p16.txt | head -3
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh m1_2460=\\\$PWD/ckpt/$B/model_jit.pt lb=\\\$PWD/ckpt/pkg_ps_tlb/model_jit.pt ld=\\\$PWD/ckpt/pkg_ps_tld/model_jit.pt\"" || exit 1
sleep 45; waitfree
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_launch2.txt; grep -a "^T__c7" p1_launch2.txt | cut -c1-200
echo CHAIN60_DONE
