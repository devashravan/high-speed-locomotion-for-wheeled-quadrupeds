#!/usr/bin/env bash
# Local chain (29 Nov, NO training): full checks of run m1 (one trained network, p2 + the fast sprint).
# m1_screen.txt (12 seeds): every checkpoint 6.52-6.61 / 6.36-6.48, wheel distance 295-316 / 185-206, wheels <= 38.0,
# no falls / contacts, hips -1.9 / -0.2, tracks 373 / 392, dip 4.1-4.4.  Candidates 2340 and 2460.
#  1. m1 @2340: posture 3 / 5 / 7 (+ delay, payload), sprint turn, battery x 3 + obstacle wheel distance
#                                              -> tools/p1_m1_2340.txt, ey_m1_2340.txt, night_d12_m1_2340.txt
#  2. 36-seed dashes of 2340 and 2460          -> tools/ps_n36m34.txt, ps_n36m46.txt
#  3. the same full gate for m1 @2460          -> tools/night_d12_m1_2460.txt ...
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
bash s_gate.sh m1_2340 pkg_m1_2340_c70 > s_gate_m1_2340.txt 2>&1
grep -a "measured\|fails:\|selfcol\|over all" night_d12_m1_2340.txt | cut -c1-200
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_m1_2340_c70 bash tools/psearch.sh n36m34 s@gate=5:6; XT_D1_NSEED=36 XT_PS_BASE=pkg_m1_2460_c70 bash tools/psearch.sh n36m46 s@gate=5:6\"" || exit 1
sleep 45; waitfree
for n in n36m34 n36m46; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  grep -a "^delay" ps_$n.txt | cut -c1-140; grep -ao "finished.*" ps_$n.txt; python ps_table.py ps_$n.txt | tail -1
done
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
bash s_gate.sh m1_2460 pkg_m1_2460_c70 > s_gate_m1_2460.txt 2>&1
grep -a "measured\|fails:\|selfcol\|over all" night_d12_m1_2460.txt | cut -c1-200
echo CHAIN56_DONE
