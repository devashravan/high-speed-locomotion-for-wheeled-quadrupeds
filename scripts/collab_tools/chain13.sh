#!/usr/bin/env bash
# Local chain (29 Nov, speed; NO training). Probe W, from Codex 179's attack on my wheel budget: p2 asks its wheels
# for ~41 rad/s; with wheel kd 0.5 and the joint's own losses (0.2 + 0.0339 w) that settles at ~38.0 rad/s unloaded
# (measured p50 38.0), and at w = 37.9 in early rear stance the motor gives 1.54 N m of the 2.21 on its line. A target
# of ~43 would free-spin at exactly 40 (the XML's design point) and put the loaded wheel on its line.
#   w1 / w2 / w3 = both axles +1 / +2 / +3 rad/s on the wheel target, sprint only (gate 5 -> 6)
#   r2 / f2      = rear only / front only +2
#  1. 12-seed dash 0 / 30 ms + posture + duty, plateau braking                 -> tools/ps_w.txt, w_dash.txt
#  2. physics-step audit: wheel speed through the stance, time above 40 rad/s  -> tools/s3_w.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
G="gate=5:6"
python -m py_compile pwrap.py ps_table.py s3_sub.py || exit 1
waitfree
scp -q $K mars_psearch.sh mars_mkt.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && mv tools/mars_mkt.sh tools/mkt.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh w id@ w1@$G,fw=1,rw=1 w2@$G,fw=2,rw=2 w3@$G,fw=3,rw=3 r2@$G,rw=2 f2@$G,fw=2\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_w.txt" > ps_w.txt 2>&1
python ps_table.py ps_w.txt | tee w_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_w.txt | head -3
bash mars_cmd.sh "cd claude_stab && bash tools/mkt.sh ww1 pkg_p2_2160_c70 '$G,fw=1,rw=1' && bash tools/mkt.sh ww2 pkg_p2_2160_c70 '$G,fw=2,rw=2' && bash tools/mkt.sh ww3 pkg_p2_2160_c70 '$G,fw=3,rw=3'" | tail -1
bash s3_sub.sh w p2=pkg_p2_2160_c70 w1=pkg_ps_ww1 w2=pkg_ps_ww2 w3=pkg_ps_ww3
grep -a "^== \|wheel   \|wheel joint speed\|^   -- \|all four\|limb cycle" s3_w.txt | cut -c1-175
echo CHAIN13_DONE
