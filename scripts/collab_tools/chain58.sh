#!/usr/bin/env bash
# Local chain (29 Nov night, NO training). m1 @2460 = the base for run m2 (battery 83 / 83 / 85, obstacles 53 of 54,
# 6.523 / 6.472). Checks agreed with Codex 190 before any training:
#  1. LAUNCH DIP (4.4 deg at command 7; 5.2 with 10 kg; 9.6 with 10 kg forward): front-support pitch feedback on m1 @2460
#     (pwrap kpf: nose-down beyond 1 deg extends the front legs, capped at 0.04 rad), gains 2 / 4 / 6
#       dash screen 12 seeds                                       -> tools/ps_p14.txt, p14_dash.txt
#       posture at 3 / 5 / 7 with delay and the two 10 kg cases    -> tools/p1_launch.txt
#  2. m1 @2460 under FLIPPED braking: 36-seed dashes + obstacle group x 3 seeds   -> ps_n36m46m.txt, egj_m46m.txt
#  3. m1 @2460 obstacle group, seeds 3 4 5 (plateau; seeds 0 1 2 gave 53 of 54)   -> egj_m46b.txt
# Starts after chain57 (marker tools/mp_screen.txt).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f mp_screen.txt ] && break; sleep 20; done
sleep 20; waitfree
B=pkg_m1_2460_c70; G="gate=5:6,dead=1,emax=0.04"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; bash tools/mkt.sh tl2 $B '$G,kpf=2' | tail -1 && bash tools/mkt.sh tl4 $B '$G,kpf=4' | tail -1 && bash tools/mkt.sh tl6 $B '$G,kpf=6' | tail -1 && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=$B bash tools/psearch.sh p14 base@gate=5:6 k2@$G,kpf=2 k4@$G,kpf=4 k6@$G,kpf=6\"" || { echo "launch batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p14.txt" > ps_p14.txt 2>&1
python ps_table.py ps_p14.txt | tee p14_dash.txt
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh m1_2460=\\\$PWD/ckpt/$B/model_jit.pt k2=\\\$PWD/ckpt/pkg_ps_tl2/model_jit.pt k4=\\\$PWD/ckpt/pkg_ps_tl4/model_jit.pt k6=\\\$PWD/ckpt/pkg_ps_tl6/model_jit.pt\"" || exit 1
sleep 45; waitfree
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_launch.txt; grep -a "^T__c7" p1_launch.txt | cut -c1-200
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_LEG_BRAKE=mirror XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh n36m46m s@gate=5:6; XT_SEEDS='0 1 2' XT_LEG_BRAKE=mirror bash tools/egj.sh m46m m1_2460=$B; XT_SEEDS='3 4 5' XT_LEG_BRAKE=plateau bash tools/egj.sh m46b m1_2460=$B\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36m46m.txt" > ps_n36m46m.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_m46m.txt" > egj_m46m.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_m46b.txt" > egj_m46b.txt 2>&1
grep -a "^delay" ps_n36m46m.txt | cut -c1-120; grep -ao "finished.*" ps_n36m46m.txt
grep -a "measured" egj_m46m.txt egj_m46b.txt | cut -c1-100
echo CHAIN58_DONE
