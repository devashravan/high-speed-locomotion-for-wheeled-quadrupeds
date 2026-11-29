#!/usr/bin/env bash
# Local chain (29 Nov, NO training). Obstacle group x 3 seeds for run s3b (egj_r3b.txt, of 54; p2 53):
# 2180 51, 2190 54, 2200 50, 2210 51, 2220 49, 2230 49, 2240 48, 2250 47, 2260 52, 2269 47. Confirm the three best:
#  1. obstacle group, seeds 3 4 5 for s3b 2260 / 2190 / 2210 (p2 six seeds 105 of 108)   -> tools/egj_r3c.txt
#  2. 36-seed dashes at 0 / 30 ms for s3b 2260 and 2190 (p2 6.049 / 6.025, 283.2 / 197.5) -> tools/ps_n36b60.txt, ps_n36b19.txt
# Starts only after chain35 has finished (its last part runs outside tmux, so the tmux check alone is not enough).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f s3s_screen.txt ] && break; sleep 20; done
sleep 30; waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_SEEDS='3 4 5' bash tools/egj.sh r3c s3b_2260=pkg_s3b_2260_c70 s3b_2190=pkg_s3b_2190_c70 s3b_2210=pkg_s3b_2210_c70; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3b_2260_c70 bash tools/psearch.sh n36b60 s@gate=5:6; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3b_2190_c70 bash tools/psearch.sh n36b19 s@gate=5:6\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_r3c.txt" > egj_r3c.txt 2>&1
grep -a "measured\|FAIL" egj_r3c.txt | cut -c1-90
for n in n36b60 n36b19; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  grep -a "^delay" ps_$n.txt | cut -c1-200; python ps_table.py ps_$n.txt | tail -1
done
echo CHAIN36_DONE
