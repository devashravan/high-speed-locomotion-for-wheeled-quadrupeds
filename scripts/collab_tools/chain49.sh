#!/usr/bin/env bash
# Local chain (29 Nov, NO training). The clone with the wheel WRAPPER does 6.527 / 6.634 on 36 seeds inside today's motor
# rules, but it is a wrapper and it fails turning (battery 76 / 70 / 78). The TRAINED networks of 26 Nov are still on
# Mars. Today's dash screen (12 seeds, 0 / 30 ms) for them:                      -> tools/ps_q1..q6.txt, old2_dash.txt
#   q1 tqwa @750 (clone distilled with the wheel cap)   q2 tqwa @757   q3 tqf @769   q4 rtpd @960
#   q5 r3d0b @718 (the raw clone)                        q6 r3d0b @718 g40
# then battery x 3 + posture for tqwa @750                                       -> tools/night_d12_tqwa750.txt, p1_tqwa750.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=pkg_tqwa_750_c70 bash tools/psearch.sh q1 tqwa750@gate=5:6; XT_PS_BASE=pkg_tqwa_757_c70 bash tools/psearch.sh q2 tqwa757@gate=5:6; XT_PS_BASE=pkg_tqf_769_c70 bash tools/psearch.sh q3 tqf769@gate=5:6; XT_PS_BASE=pkg_rtpd_960_c70 bash tools/psearch.sh q4 rtpd960@gate=5:6; XT_PS_BASE=pkg_r3d0b_718_c70 bash tools/psearch.sh q5 r3d0b718@gate=5:6; XT_PS_BASE=pkg_r3d0b_718_g40_c70 bash tools/psearch.sh q6 r3d0b718g40@gate=5:6\"" || exit 1
sleep 45; waitfree
: > old2_dash.txt
for n in q1 q2 q3 q4 q5 q6; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  python ps_table.py ps_$n.txt | tail -1 | tee -a old2_dash.txt
  grep -a "Traceback\|Error" ps_$n.txt | head -2
done
echo OLD2_DONE
waitfree
bash s_gate.sh tqwa750 pkg_tqwa_750_c70 > s_gate_tqwa750.txt 2>&1
tail -12 night_d12_tqwa750.txt | cut -c1-200
grep -a "^T__c[357] \|^T__c7_" p1_tqwa750.txt | grep tqwa750 | cut -c1-240
echo CHAIN49_DONE
