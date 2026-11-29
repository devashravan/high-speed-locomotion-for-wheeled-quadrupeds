#!/usr/bin/env bash
# Local chain (29 Nov, NO training). old_dash.txt: the Robust3 clone with the 40 rad/s wheel wrapper (pkg_clone_w40)
# does 6.526 / 6.631 m/s on TODAY's dash screen with wheels at 37.3 rad/s, time at the torque limit 12.3 / 31.9 / 34.2 %
# (inside the 35 % rule as measured today), wheel distance 302.1 / 185.5, pitch +0.1, dip 4.1, no falls, no contacts.
# Find out what it is and what its defects are:
#  1. what the package is (files, spec)                                  -> tools/cw40_info.txt
#  2. 36-seed dashes at 0 / 30 ms                                        -> tools/ps_n36cw.txt
#  3. judges' battery x 3 noise seeds + obstacle wheel distance          -> tools/night_d12_clonew40.txt
#  4. posture at commands 3 / 5 / 7 (+ delay, payload) against e6        -> tools/p1_clonew40.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/ckpt; for p in pkg_clone_w40 pkg_clone718_gm pkg_clone_p95; do echo "== $p"; ls -la --time-style=+%m-%d_%H:%M $p | cut -c20-120; cat $p/spec.txt $p/README* 2>/dev/null | head -12; done; grep -rn "clone_w40" ../tools/*.sh ../tools/*.py 2>/dev/null | cut -c1-260 | head -6' > cw40_info.txt 2>&1
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_clone_w40 bash tools/psearch.sh n36cw clonew40@gate=5:6\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36cw.txt" > ps_n36cw.txt 2>&1
grep -a "^delay" ps_n36cw.txt | cut -c1-150; grep -ao "finished.*" ps_n36cw.txt; python ps_table.py ps_n36cw.txt | tail -1
waitfree
bash s_gate.sh clonew40 pkg_clone_w40 > s_gate_clonew40.txt 2>&1
tail -12 night_d12_clonew40.txt | cut -c1-200
grep -a "^T__c[357] \|^T__c7_" p1_clonew40.txt | grep clonew40 | cut -c1-240
echo CHAIN48_DONE
