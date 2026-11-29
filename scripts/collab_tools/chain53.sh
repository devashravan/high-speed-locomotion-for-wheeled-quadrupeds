#!/usr/bin/env bash
# Local chain (29 Nov, NO training). the team lead: "cant we make it something like whenever it detects an obstacle switch
# back to p2??". The robot has no camera: an obstacle shows only as a shaken trunk after the first contact. Gate
# already in tools/mixwrap.py: qg = L -> the fast network fades out when max over the 6-frame history of
# |roll rate| + |pitch rate| passes L rad/s (zero at 1.25 L); p2 then drives until the trunk is calm again.
# Teacher base = mz_1 (p2 + command-gated tqwa750 with hips out 0.03: 6.482 / 6.521).
#   1 L = 4     2 L = 6     3 L = 8     4 L = 10     5 L = 12
#  a. 12-seed dash screen: the speed must stay (else L is inside the fast gait's own shake)   -> tools/mq_screen.txt
#  b. obstacle group x seeds 0 1 2 for all five + mz_1 without the gate (p2 53 of 54)          -> tools/egj_mq.txt
# Starts after chain52 (the battery of the plain command-switch policy).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do grep -qa "over all" night_d12_my3.txt 2>/dev/null && break; sleep 20; done
sleep 20; waitfree
P=ckpt/pkg_p2_2160_c70/model_jit.pt; D=ckpt/pkg_ps_th3/model_jit.pt
M="~/venvs/dhav/bin/python -W ignore tools/mixwrap.py"; G="gate=5:6,st=0.2:0.6"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_mq && mkdir -p \$R && $M $P $D \$R/model_1_jit.pt $G,qg=4 | tail -1 && $M $P $D \$R/model_2_jit.pt $G,qg=6 | tail -1 && $M $P $D \$R/model_3_jit.pt $G,qg=8 | tail -1 && $M $P $D \$R/model_4_jit.pt $G,qg=10 | tail -1 && $M $P $D \$R/model_5_jit.pt $G,qg=12 | tail -1 && ls \$R | tr '\n' ' '; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'" > mq_build.txt 2>&1
grep -q "model_5_jit.pt" mq_build.txt || { echo "mix build failed"; tail -4 mq_build.txt | cut -c1-200; exit 1; }
waitfree
XT_JOBS=13 bash e_screen.sh mq 1 2 3 4 5 > /dev/null 2>&1
cat es_mq.txt es_mq_over95.txt > mq_screen_raw.txt 2>/dev/null
python ps_table.py mq_screen_raw.txt | tee mq_screen.txt
grep -a "disk low\|not exported\|Traceback" es_mq.txt | head -3
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 500 ] && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh mq mz_1=pkg_mz_1_c70 mq_1=pkg_mq_1_c70 mq_2=pkg_mq_2_c70 mq_3=pkg_mq_3_c70 mq_4=pkg_mq_4_c70 mq_5=pkg_mq_5_c70\"" || { echo "obstacle batch not started (disk?)"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_mq.txt" > egj_mq.txt 2>&1
grep -a "measured" egj_mq.txt | cut -c1-60
echo CHAIN53_DONE
