#!/usr/bin/env bash
# Local chain (29 Nov, NO training; nose-down teacher). egj_p6.txt: obstacles of 54 = rc2 (rear fold + rear knee 0.02
# straighter, nothing on the front legs) 53, A 51, F 50, rc4 45; p2 53. More samples for rc2, the obstacle-neutral one:
#  1. obstacle group, seeds 3 4 5 for rc2 and F (p2 six seeds: 105 of 108)        -> tools/egj_p7.txt
#  2. 10 cm blocks forensics, 12 seeds, rc2 (p2: 0 of 12, 178 mm)                 -> tools/s4_blk_rc2.txt
#  3. 36-seed dashes at 0 / 30 ms for rc2 (p2: 6.049 / 6.025, 283.2 / 197.5)      -> tools/ps_n36r.txt
# Runs in tmux claude_eg (never claude_ps: egj.sh waits for that name to disappear).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
sleep 30; waitfree
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && rm -rf speed/s4_o && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_ps_trc2 bash tools/psearch.sh n36r s@gate=5:6; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o rc2_blocks=\\\$PWD/ckpt/pkg_ps_trc2/model_jit.pt > speed/s4_blk_rc2.txt 2>&1; rm -rf speed/s4_o; XT_SEEDS='3 4 5' bash tools/egj.sh p7 rc2=pkg_ps_trc2 F=pkg_ps_tf6\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_p7.txt" > egj_p7.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_rc2.txt" > s4_blk_rc2.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36r.txt" > ps_n36r.txt 2>&1
grep -a "measured\|FAIL" egj_p7.txt | cut -c1-120
grep -a "^== \|seed " s4_blk_rc2.txt | cut -c1-220
grep -a "^delay" ps_n36r.txt | cut -c1-420
python ps_table.py ps_n36r.txt | tail -2
echo CHAIN33_DONE
