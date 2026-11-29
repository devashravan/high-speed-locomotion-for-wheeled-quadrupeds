#!/usr/bin/env bash
# Local chain (29 Nov, NO training; Codex 188 audit of the 6.5): the trained fast network tqwa @750 on fresh seeds and
# under the flipped braking law, while m1 finishes training.
#  1. 36-seed dashes, plateau braking          -> tools/ps_n36tq.txt
#  2. 36-seed dashes, flipped braking (mirror) -> tools/ps_n36tqm.txt   (p2 flipped: 6.146 / 6.005, 16 contacts of 36)
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 500 ] && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_D1_NSEED=36 XT_PS_BASE=pkg_tqwa_750_c70 bash tools/psearch.sh n36tq tqwa750@gate=5:6; XT_LEG_BRAKE=mirror XT_D1_NSEED=36 XT_PS_BASE=pkg_tqwa_750_c70 bash tools/psearch.sh n36tqm tqwa750m@gate=5:6\"" || exit 1
sleep 45; waitfree
for n in n36tq n36tqm; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  grep -a "^delay" ps_$n.txt | cut -c1-140; grep -ao "finished.*" ps_$n.txt; python ps_table.py ps_$n.txt | tail -1
done
echo CHAIN55_DONE
