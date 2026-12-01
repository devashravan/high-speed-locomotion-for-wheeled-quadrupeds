#!/usr/bin/env bash
# Local chain (30 Nov, NO training). chain68: lane offsets +-0.075 / +-0.10 changed NOTHING on obstacles under the
# flipped law (m2a @2590: base 20 of 54, +-0.075 15, +-0.10 17; self-collision fails 34 / 39 / 37). Before any bigger
# sweep: WHAT touches? First-contact forensics (tools/s4_coll.py, physics-substep logger), flipped law, no delay,
# command max, 12 noise seeds, on 10 cm blocks and 10 cm bars, for the base, +-0.10 and +-0.15 lanes.
#  0. fetch the dash batch chain69 started (ps_lb.txt)                         -> lb_dash.txt
#  1. forensics                                                                -> s4_lane_blocks.txt, s4_lane_bars.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
sleep 5; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_lb.txt" > ps_lb.txt 2>&1
python ps_table.py ps_lb.txt | tee lb_dash.txt
grep -a "^delay" ps_lb.txt | cut -c1-110
grep -a "PS_FAIL\|Traceback" ps_lb.txt | head -3
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
P="base=\\\$PWD/ckpt/pkg_ps_lbb/model_jit.pt l10=\\\$PWD/ckpt/pkg_ps_lb10/model_jit.pt l15=\\\$PWD/ckpt/pkg_ps_lb15/model_jit.pt"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/s4_o; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_s4 \"export XT_LEG_BRAKE=mirror XT_S4_LAG=0 XT_S4_CMD=max; XT_S4_ARGS='--distance 100 --terrain blocks --terrain-height 0.10' $S4 speed/s4_o $P > speed/s4_lane_blocks.txt 2>&1; rm -rf speed/s4_o; XT_S4_ARGS='--distance 100 --terrain bars --terrain-height 0.10' $S4 speed/s4_o $P > speed/s4_lane_bars.txt 2>&1; rm -rf speed/s4_o\"" || { echo "forensics not started"; exit 1; }
sleep 30; waitfree
for t in blocks bars; do XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_lane_$t.txt" > s4_lane_$t.txt 2>&1; echo "--- $t"; grep -a "^== \|first contact\|rror" s4_lane_$t.txt | cut -c1-200; done
echo CHAIN70_DONE
