#!/usr/bin/env bash
# Local chain (30 Nov, NO training). m2a kept the speed (6.50 / 6.38-6.45) and fixed the launch dip (3.7-3.8), but under
# FLIPPED braking with 30 ms delay every checkpoint still touches wheels in 12 of 12 dashes (m1 @2460: 11 of 12 + 1
# fall); the training log shows the flipped-braking quantities flat over 300 updates. PPO at this step size does not
# move it; what has moved this policy all along is a wrapper teacher + copy. So, on m2a @2590 under flipped braking:
#  1. first-contact forensics, flat dash, 30 ms, 12 seeds: which wheels, when, at what speed  -> tools/s4_m2a_flip.txt
#  2. the 28 Nov guards (pwrap): calf target-lead caps fkc / rkc, predictive same-side guard pgf / pgr + speed term
#     12-seed dashes at 0 / 30 ms, flipped braking                                          -> tools/ps_p17.txt, p17_dash.txt
#       a fkc .9   b fkc .6   c rkc .9   d rkc .6   e pgf .9 + pgk .05   f pgr .9 + pgk .05
#       g pgf .7 + pgr .7 + pgk .05   h fkc .7 + rkc .7
# Starts after chain62 (marker tools/egj_m2d.txt).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f egj_m2d.txt ] && break; sleep 20; done
sleep 20; waitfree
B=pkg_m2a_2590_c70
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/s4_o; XT_LEG_BRAKE=mirror XT_S4_LAG=30 XT_S4_CMD=max XT_S4_ARGS='--distance 100' ~/venvs/dhav/bin/python -W ignore tools/s4_coll.py speed/s4_o m2a_2590_flip30=\$PWD/ckpt/$B/model_jit.pt 2>&1 | tail -40; ls speed/s4_o 2>/dev/null | head -3; tail -5 speed/s4_o/m2a_2590_flip30/S__s0.log 2>/dev/null | cut -c1-200; rm -rf speed/s4_o" > s4_m2a_flip.txt 2>&1
grep -a "^== \|seed \|rror" s4_m2a_flip.txt | cut -c1-230 | head -20
waitfree
G="gate=5:6"
V="a@$G,fkc=0.9 b@$G,fkc=0.6 c@$G,rkc=0.9 d@$G,rkc=0.6 e@$G,pgf=0.9,pgk=0.05 f@$G,pgr=0.9,pgk=0.05 g@$G,pgf=0.7,pgr=0.7,pgk=0.05 h@$G,fkc=0.7,rkc=0.7"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 500 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh p17 base@$G $V\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p17.txt" > ps_p17.txt 2>&1
python ps_table.py ps_p17.txt | tee p17_dash.txt
grep -a "PS_FAIL\|Traceback" ps_p17.txt | head -3
echo CHAIN63_DONE
