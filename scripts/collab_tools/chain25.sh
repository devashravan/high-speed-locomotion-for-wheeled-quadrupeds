#!/usr/bin/env bash
# Local chain (29 Nov, NO training; the team lead: "at least observe the best one, 51/54, what are those 3 failures").
# s3a @2269 loses 3 of the 9 blocks_10cm runs of the obstacle group (p2 @2160: 1 of 9). Same forensics as chain10 for
# p2: 10 cm blocks, command max, 100 m, 12 noise seeds, plateau braking, physics-step log of the first robot-robot
# contact, the same-side axle distance and the falls. p2 reference (s4_blk_p.txt): 0 of 12 with a contact, min 178 mm.
#   -> tools/s4_blk_s3a.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
scp -q $K patch_sub.py s4_coll.py mars@10.61.0.192:claude_stab/tools/ || exit 1
R="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] || { echo disk low; exit 1; }; cp rith/scripts/eval_scenario_dhav1w.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python tools/patch_sub.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python -m py_compile rith/scripts/eval_scenario_dhav1w_sub.py || exit 1; rm -rf speed/s4_o; tmux new-session -d -s claude_s4 \"export XT_S4_LAG=0 XT_S4_CMD=max XT_LEG_BRAKE=plateau XT_S4_ARGS='$A'; $R speed/s4_o s3a2269_blocks=\$PWD/ckpt/pkg_s3a_2269_c70/model_jit.pt > speed/s4_blk_s3a.txt 2>&1; rm -rf speed/s4_o; $R speed/s4_o p2_blocks=\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt > speed/s4_blk_p2b.txt 2>&1; rm -rf speed/s4_o\"" || exit 1
sleep 30; waitfree
for f in s4_blk_s3a s4_blk_p2b; do XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/$f.txt" > $f.txt 2>&1; done
grep -a "^== \|seed \|Traceback\|rror" s4_blk_s3a.txt s4_blk_p2b.txt | cut -c1-230
echo CHAIN25_DONE
