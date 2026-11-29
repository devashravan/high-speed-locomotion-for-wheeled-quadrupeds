#!/usr/bin/env bash
# Local chain (29 Nov, NO training): hand-over test, second try. mx_screen.txt: every variant was SLOWER than both
# parents at no delay (5.82-5.96), also variant 3 that should have been the donor alone at command 7. Cause: the
# straight-command gate was full only for |yaw command| <= 0.05, and the dash runs with heading hold, which sends
# small yaw commands; g flickered and the two gaits were mixed. Now: full for |yaw| <= 0.3 (st=0.2:0.6).
#   1 p2 -> tqwa750, wheels 30:36       2 p2 -> tqwa750, wheels 34:38      3 p2 -> tqwa750, no wheel gate (= donor at top command)
#   4 p2 -> raw clone 718, wheels 30:36  5 s3d2270 -> tqwa750, wheels 30:36  6 p2 -> tqwa750, wheels 36:39
#  0. free disk: raw traces (timeseries.npz) of finished batches; fetch the battery of tqwa750 -> night_d12_tqwa750.txt
#  a. 12-seed dash screen                                             -> tools/my_screen.txt
#  b. obstacle group x seeds 0 1 2 for 1 and 5                        -> tools/egj_my.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
bash gate_chain.sh fetch tqwa750 > night_d12_tqwa750.txt 2>&1; grep -a "measured\|over all" night_d12_tqwa750.txt | cut -c1-110
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab && find speed -name timeseries.npz -delete; rm -rf ckpt/pkg_mx_2_c70 ckpt/pkg_mx_3_c70 ckpt/pkg_mx_4_c70 ckpt/pkg_mx_5_c70 ckpt/pkg_mx_6_c70 ckpt/pkg_mx_7_c70; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
P=ckpt/pkg_p2_2160_c70/model_jit.pt; T=ckpt/pkg_tqwa_750_c70/model_jit.pt; S=ckpt/pkg_s3d_2270_c70/model_jit.pt
M="~/venvs/dhav/bin/python -W ignore tools/mixwrap.py"; G="gate=5:6,st=0.2:0.6"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_my && mkdir -p \$R && $M $P $T \$R/model_1_jit.pt $G,wg=30:36 | tail -1 && $M $P $T \$R/model_2_jit.pt $G,wg=34:38 | tail -1 && $M $P $T \$R/model_3_jit.pt $G | tail -1 && $M $P ckpt/pkg_r3d0b_718_c70/model_jit.pt \$R/model_4_jit.pt $G,wg=30:36 | tail -1 && $M $S $T \$R/model_5_jit.pt $G,wg=30:36 | tail -1 && $M $P $T \$R/model_6_jit.pt $G,wg=36:39 | tail -1 && ls \$R | tr '\n' ' '" > my_build.txt 2>&1
grep -q "model_6_jit.pt" my_build.txt || { echo "mix build failed"; tail -3 my_build.txt | cut -c1-200; exit 1; }
waitfree
XT_JOBS=13 bash e_screen.sh my 1 2 3 4 5 6 > /dev/null 2>&1
cat es_my.txt es_my_over95.txt > my_screen_raw.txt 2>/dev/null
python ps_table.py my_screen_raw.txt | tee my_screen.txt
grep -a "disk low\|not exported\|Traceback" es_my.txt | head -3
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh my my_1=pkg_my_1_c70 my_5=pkg_my_5_c70\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_my.txt" > egj_my.txt 2>&1
grep -a "measured\|FAIL" egj_my.txt | cut -c1-90
echo CHAIN51_DONE
