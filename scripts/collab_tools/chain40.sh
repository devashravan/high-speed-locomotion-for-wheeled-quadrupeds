#!/usr/bin/env bash
# Local chain (29 Nov, NO training). p8_dash.txt: the teacher "b" = p2 + rear fold 0.12 + front knee -0.025 + rear knee
# +0.01 has speed, pitch and wheel distance together on 12 seeds: 6.155 / 6.205, pitch -1.9, 284.0 / 209.9
# (p2 on 36 seeds 6.049 / 6.025, -1.8, 283.2 / 197.5). Verify it as the teacher for a run s3c:
#  1. 36-seed dashes                                   -> tools/ps_n36tb5.txt
#  2. obstacle group x seeds 0 1 2 (p2 53 of 54)       -> tools/egj_tb5.txt
#  3. 10 cm blocks forensics, 12 seeds                 -> tools/s4_blk_tb5.txt
#  4. bracket, 12 seeds: rear knee +0.005 / +0.015     -> tools/ps_p11.txt, p11_dash.txt
# then chain39.sh (checks of s3b @2260 and blend 1).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
sleep 20; waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && bash tools/mkt.sh tb5 pkg_p2_2160_c70 '$R,fc=-0.025,rc=0.01' | tail -1 && rm -rf speed/s4_o && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_ps_tb5 bash tools/psearch.sh n36tb5 s@gate=5:6; XT_SEEDS='0 1 2' bash tools/egj.sh tb5 tb5=pkg_ps_tb5; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o tb5_blocks=\\\$PWD/ckpt/pkg_ps_tb5/model_jit.pt > speed/s4_blk_tb5.txt 2>&1; rm -rf speed/s4_o; XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh p11 j@$R,fc=-0.025,rc=0.005 k@$R,fc=-0.025,rc=0.015\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36tb5.txt" > ps_n36tb5.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_tb5.txt" > egj_tb5.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_tb5.txt" > s4_blk_tb5.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p11.txt" > ps_p11.txt 2>&1
grep -a "^delay" ps_n36tb5.txt | cut -c1-200; python ps_table.py ps_n36tb5.txt | tail -1
grep -a "measured\|FAIL" egj_tb5.txt | cut -c1-90
grep -a "^== " s4_blk_tb5.txt | cut -c1-230
python ps_table.py ps_p11.txt | tee p11_dash.txt
echo CHAIN40_DONE > chain40_done.txt
bash chain39.sh 2>&1 | tail -30
echo CHAIN40_DONE
