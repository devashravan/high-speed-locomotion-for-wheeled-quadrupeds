#!/usr/bin/env bash
# Local chain (29 Nov ~00:15, NO training; Codex 176 asked for it): what touches first on the OBSTACLE cases under
# mirrored braking with NO delay? p2 @2160, command max, 100 m, 12 noise seeds, physics-step log (tools/s4_coll.py).
#   blocks 10 cm -> tools/s4_blk_m.txt       bars 10 cm -> tools/s4_bar_m.txt      blocks, plateau law -> tools/s4_blk_p.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile s4_coll.py patch_sub.py || exit 1
waitfree
scp -q $K patch_sub.py s4_coll.py mars@10.61.0.192:claude_stab/tools/ || exit 1
R="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
P="\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt"
bash mars_cmd.sh "cd claude_stab; cp rith/scripts/eval_scenario_dhav1w.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python tools/patch_sub.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python -m py_compile rith/scripts/eval_scenario_dhav1w_sub.py || exit 1; rm -rf speed/s4_o; tmux new-session -d -s claude_s4 \"export XT_S4_LAG=0 XT_S4_CMD=max; XT_LEG_BRAKE=mirror XT_S4_ARGS='--distance 100 --terrain blocks --terrain-height 0.10' $R speed/s4_o p2_blocks_mirror=$P > speed/s4_blk_m.txt 2>&1; rm -rf speed/s4_o; XT_LEG_BRAKE=mirror XT_S4_ARGS='--distance 100 --terrain bars --terrain-height 0.10' $R speed/s4_o p2_bars_mirror=$P > speed/s4_bar_m.txt 2>&1; rm -rf speed/s4_o; XT_LEG_BRAKE=plateau XT_S4_ARGS='--distance 100 --terrain blocks --terrain-height 0.10' $R speed/s4_o p2_blocks_plateau=$P > speed/s4_blk_p.txt 2>&1; rm -rf speed/s4_o\"" || exit 1
sleep 30; waitfree
for f in s4_blk_m s4_bar_m s4_blk_p; do bash mars_cmd.sh "cat claude_stab/speed/$f.txt" > $f.txt 2>&1; done
grep -a "^== \|seed \|Traceback\|rror" s4_blk_m.txt s4_bar_m.txt s4_blk_p.txt | cut -c1-230
echo CHAIN10_DONE
