#!/usr/bin/env bash
# Local chain (29 Nov, NO training). s3a @2240 is the one checkpoint with p2's obstacle score (53 of 54 on seeds 0-2),
# pitch -2.1, peak 6.091 / 6.166; neighbours score 40-51, so confirm it before believing it:
#  1. obstacle group, noise seeds 3 4 5 (p2 six seeds: 105 of 108)                    -> tools/egj_c40.txt
#  2. 10 cm blocks forensics, 12 seeds (p2 0 of 12 contacts, 178 mm)                   -> tools/s4_blk_c40.txt
#  3. 36-seed dashes at 0 / 30 ms for 2240 and for p2 (per-seed wheel distances: is the delayed-distance miss a
#     worst-seed effect or a shift?)                                                   -> tools/ps_n36a.txt, ps_n36p.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
scp -q $K mars_psearch.sh mars@10.61.0.192:claude_stab/tools/psearch.sh || exit 1
R="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] || { echo disk low; exit 1; }; rm -rf speed/s4_o; tmux new-session -d -s claude_eg \"XT_SEEDS='3 4 5' XT_LEG_BRAKE=plateau bash tools/egj.sh c40 s3a_2240=pkg_s3a_2240_c70; export XT_LEG_BRAKE=plateau; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $R speed/s4_o s3a2240_blocks=\\\$PWD/ckpt/pkg_s3a_2240_c70/model_jit.pt > speed/s4_blk_c40.txt 2>&1; rm -rf speed/s4_o; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3a_2240_c70 bash tools/psearch.sh n36a s@gate=5:6; XT_D1_NSEED=36 XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh n36p p@gate=5:6\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_c40.txt" > egj_c40.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_c40.txt" > s4_blk_c40.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36a.txt" > ps_n36a.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36p.txt" > ps_n36p.txt 2>&1
grep -a "measured\|FAIL" egj_c40.txt | cut -c1-120
grep -a "^== \|seed " s4_blk_c40.txt | cut -c1-220
grep -a "^delay" ps_n36a.txt ps_n36p.txt | cut -c1-420
echo CHAIN29_DONE
