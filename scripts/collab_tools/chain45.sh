#!/usr/bin/env bash
# Local chain (29 Nov, NO training). p12_dash.txt: teacher "c" = p2 + rear fold 0.12 + rear thigh back 0.01 + rear knee
# +0.02 + front knee -0.025 is the fastest wrapper that is inside every posture limit on 12 seeds:
# 6.186 / 6.158, wheel distance 288.2 / 213.3, pitch -2.0, dip 3.4, wheels 39.6 (p2 6.049 / 6.025, 283.2 / 197.5).
# Verify it as the teacher of run s3d (which STARTS from the fast checkpoint s3b @2260):
#  1. 36-seed dashes                               -> tools/ps_n36tc7.txt
#  2. obstacle group x seeds 0 1 2 (p2 53 of 54)   -> tools/egj_tc7.txt
#  3. 10 cm blocks forensics, 12 seeds             -> tools/s4_blk_tc7.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && bash tools/mkt.sh tc7 pkg_p2_2160_c70 '$R,rt=0.01,rc=0.02,fc=-0.025' | tail -1 && rm -rf speed/s4_o && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_ps_tc7 bash tools/psearch.sh n36tc7 s@gate=5:6; XT_SEEDS='0 1 2' bash tools/egj.sh tc7 tc7=pkg_ps_tc7; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o tc7_blocks=\\\$PWD/ckpt/pkg_ps_tc7/model_jit.pt > speed/s4_blk_tc7.txt 2>&1; rm -rf speed/s4_o\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36tc7.txt" > ps_n36tc7.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_tc7.txt" > egj_tc7.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_tc7.txt" > s4_blk_tc7.txt 2>&1
grep -a "^delay" ps_n36tc7.txt | cut -c1-140; python ps_table.py ps_n36tc7.txt | tail -1
grep -a "measured\|FAIL" egj_tc7.txt | cut -c1-90
grep -a "^== " s4_blk_tc7.txt | cut -c1-230
echo CHAIN45_DONE
