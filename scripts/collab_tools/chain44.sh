#!/usr/bin/env bash
# Local chain (29 Nov, NO training). the team lead: "i need speed ... this phase has so many high speed checkpoints, instead
# of rejecting why dont we improve on them". So the base is now the FAST checkpoint and each defect gets a fix.
# (i) On s3b @2260 (6.165 / 6.146; defects: pitch -2.2, flat wheel distance 277.9 / 194.9), 12 seeds:
#       a fc -.0125          b fc -.02               c fold +.04, fc -.02        d fold +.06, fc -.02
#       e fold +.06, fc -.025, rc .005      f fold +.04, rt .01, fc -.025      g rt .01, fc -.02      h fold +.08, fc -.025
#     (fc = front knee shorter: widens the wheel distance and lowers the nose; fold = more rear knee fold in swing,
#      the students have only ~65 % of it; rt = rear thigh back, the lever of the 6.226 wrapper)
#                                                                                 -> tools/ps_p13.txt, p13_dash.txt
# (ii) On p2 @2160, the 6.226 wrapper (rear fold .12 + rear thigh back .02, pitch -3.4) with the pitch fixes:
#       a rt .02 + rc .04 + fc -.025     b rt .02 + rc .03 + fc -.025     c rt .01 + rc .02 + fc -.025
#       d rt .01 + rc .03 + fc -.025     e rt .02 + rc .04 + fc -.0375    f rt .015 + rc .03 + fc -.03
#                                                                                 -> tools/ps_p12.txt, p12_dash.txt
# Starts after chain43 (marker tools/egj_s3m.txt).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 900); do [ -f egj_s3m.txt ] && break; sleep 20; done
sleep 30; waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"; O="kff=0,gate=5:6,wg=30:36"
W="a@$O,kfr=0,fc=-0.0125 b@$O,kfr=0,fc=-0.02 c@$O,kfr=0.04,fc=-0.02 d@$O,kfr=0.06,fc=-0.02 e@$O,kfr=0.06,fc=-0.025,rc=0.005 f@$O,kfr=0.04,rt=0.01,fc=-0.025 g@$O,kfr=0,rt=0.01,fc=-0.02 h@$O,kfr=0.08,fc=-0.025"
V="a@$R,rt=0.02,rc=0.04,fc=-0.025 b@$R,rt=0.02,rc=0.03,fc=-0.025 c@$R,rt=0.01,rc=0.02,fc=-0.025 d@$R,rt=0.01,rc=0.03,fc=-0.025 e@$R,rt=0.02,rc=0.04,fc=-0.0375 f@$R,rt=0.015,rc=0.03,fc=-0.03"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=pkg_s3b_2260_c70 bash tools/psearch.sh p13 $W; XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh p12 $V\"" || exit 1
sleep 45; waitfree
for n in p13 p12; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  python ps_table.py ps_$n.txt | tee ${n}_dash.txt
done
echo CHAIN44_DONE
