#!/usr/bin/env bash
# Local chain (29 Nov, NO training): HAND-OVER TEST. old2_dash.txt: the trained net tqwa @750 (clone distilled with the
# wheel cap, 26 Nov) does 6.505 / 6.558 m/s with wheels 37.3 rad/s and time at the limit 2.3 / 32.0 / 34.5 %, but has
# launch dip 4.1, hips 5 deg in, tracks 338 / 345, and its family fails turning and obstacles. p2 @2160 has all of that
# right and tops out at 6.05. Wrapper (tools/mixwrap.py): out = p2 + g * (donor - p2), g from observed quantities only
# (forward command 5 -> 6, straight commands, wheels spun up, optional trunk-shake fade-out).
#   1 tqwa750, wheels 30:36      2 tqwa750, wheels 34:38      3 tqwa750, no wheel gate (donor does the launch)
#   4 tqwa750, wheels 30:36, shake 6      5 tqwa750, wheels 30:36, shake 9      6 raw clone r3d0b718, wheels 30:36
#   7 tqf769, wheels 30:36
#  a. 12-seed dash screen (peak, launch dip, pitch, tracks, hips, wheel distance, duty) -> tools/mx_screen.txt
#  b. obstacle group x seeds 0 1 2 for 1, 4, 5 (p2 53 of 54; clone + wheel cap 40 of 54)  -> tools/egj_mx.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
scp -q $K mars_mixwrap.py mars@10.61.0.192:claude_stab/tools/mixwrap.py || exit 1
P=ckpt/pkg_p2_2160_c70/model_jit.pt; T=ckpt/pkg_tqwa_750_c70/model_jit.pt
M="~/venvs/dhav/bin/python -W ignore tools/mixwrap.py"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_mx && mkdir -p \$R && $M $P $T \$R/model_1_jit.pt gate=5:6,wg=30:36 && $M $P $T \$R/model_2_jit.pt gate=5:6,wg=34:38 | tail -1 && $M $P $T \$R/model_3_jit.pt gate=5:6 | tail -1 && $M $P $T \$R/model_4_jit.pt gate=5:6,wg=30:36,qg=6 | tail -1 && $M $P $T \$R/model_5_jit.pt gate=5:6,wg=30:36,qg=9 | tail -1 && $M $P ckpt/pkg_r3d0b_718_c70/model_jit.pt \$R/model_6_jit.pt gate=5:6,wg=30:36 | tail -1 && $M $P ckpt/pkg_tqf_769_c70/model_jit.pt \$R/model_7_jit.pt gate=5:6,wg=30:36 | tail -1 && ls \$R | tr '\n' ' '" > mx_build.txt 2>&1
cut -c1-260 mx_build.txt | tail -12
grep -q "model_7_jit.pt" mx_build.txt || { echo "mix build failed"; exit 1; }
waitfree
XT_JOBS=13 bash e_screen.sh mx 1 2 3 4 5 6 7 > /dev/null 2>&1
cat es_mx.txt es_mx_over95.txt > mx_screen_raw.txt 2>/dev/null
python ps_table.py mx_screen_raw.txt | tee mx_screen.txt
grep -a "disk low\|not exported\|Traceback" es_mx.txt | head -3
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh mx mx_1=pkg_mx_1_c70 mx_4=pkg_mx_4_c70 mx_5=pkg_mx_5_c70\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_mx.txt" > egj_mx.txt 2>&1
grep -a "measured\|FAIL" egj_mx.txt | cut -c1-90
echo CHAIN50_DONE
