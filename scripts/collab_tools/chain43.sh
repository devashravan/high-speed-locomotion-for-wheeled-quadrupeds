#!/usr/bin/env bash
# Local chain (29 Nov, NO training). Discord 29 Nov: "torque speed curve will be used in the evaluation, for the braking
# you can just flip the motoring curve". Every s3a / s3b / s3c number so far is under plateau braking. One screen of
# the two speed candidates under the FLIPPED law as I read it (XT_LEG_BRAKE=mirror: braking limit = motoring curve):
#  1. 36-seed dashes at 0 / 30 ms: s3c @2260, s3b @2260      -> tools/ps_n36mc.txt, ps_n36mb.txt
#     (p2 flipped, 36 seeds: 6.146 / 6.005, distance 283.6 / 155.9, 16 self-collisions of 36 at 30 ms)
#  2. obstacle group x seeds 0 1 2: p2 (reference, 29 of 54 on 28 Nov), s3c @2260, s3b @2260   -> tools/egj_s3m.txt
# Starts after chain42 (marker tools/egj_s3v.txt).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f egj_s3v.txt ] && break; sleep 20; done
sleep 30; waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3c_2260_c70 bash tools/psearch.sh n36mc s@gate=5:6; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3b_2260_c70 bash tools/psearch.sh n36mb s@gate=5:6; XT_SEEDS='0 1 2' bash tools/egj.sh s3m p2_2160=pkg_p2_2160_c70 s3c_2260=pkg_s3c_2260_c70 s3b_2260=pkg_s3b_2260_c70\"" || exit 1
sleep 45; waitfree
for n in n36mc n36mb; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  grep -a "^delay" ps_$n.txt | cut -c1-140; grep -a "^delay" ps_$n.txt | grep -o "finished.*" ; python ps_table.py ps_$n.txt | tail -1
done
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3m.txt" > egj_s3m.txt 2>&1
grep -a "measured" egj_s3m.txt | cut -c1-60
echo CHAIN43_DONE
