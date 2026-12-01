#!/usr/bin/env bash
# Local chain (30 Nov, NO training): every model-card number of s3d @2270 again under the organiser's motor law =
# measured leg curve + braking = the motoring curve flipped (XT_LEG_BRAKE=mirror). The team lead: "i need all stats
# with updated motor curve".
#  0. Mars evalhs/_actuator.py learns a default from ~/claude_stab/LEG_BRAKE_DEFAULT (env still wins); file = mirror
#  1. full gate (posture, sprint turn, battery x 3 + obstacle wheel distance, turning 1/2/4, braking) -> *_s3d_2270.txt
#     (the plateau versions are kept as *_plateau.txt)
#  2. 36-seed dash at 0 / 30 ms -> ps_n36d70m.txt ; obstacles seeds 3 4 5 -> egj_s3fm.txt
#  3. flag file removed again
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
B=pkg_s3d_2270_c70
waitfree
scp -q $K mars_evalsrc/_actuator.py mars@10.61.0.192:claude_stab/evalhs/scripts/_actuator.py || exit 1
XT_HOST=mars bash mars_cmd.sh "echo mirror > claude_stab/LEG_BRAKE_DEFAULT; cd claude_stab/evalhs/scripts && ~/venvs/dhav/bin/python -c 'import _actuator as a; print(\"mars brake mirror =\", a._XT_BRAKE_MIRROR)'" || exit 1
for f in p1_s3d_2270 ey_s3d_2270 night_d12_s3d_2270; do [ -f $f.txt ] && [ ! -f ${f}_plateau.txt ] && cp $f.txt ${f}_plateau.txt; done
bash s3_gate.sh s3d 2270 > /dev/null 2>&1
for f in ym brake; do cp s3g_$f.txt s3g_${f}_d70m.txt; done
grep -a "measured\|fails:\|over all\|selfcol" night_d12_s3d_2270.txt | cut -c1-200
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh n36d70m s@gate=5:6; XT_SEEDS='3 4 5' bash tools/egj.sh s3fm s3d_2270=$B\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36d70m.txt" > ps_n36d70m.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3fm.txt" > egj_s3fm.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "rm -f claude_stab/LEG_BRAKE_DEFAULT; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
grep -a "^delay" ps_n36d70m.txt | cut -c1-130; python ps_table.py ps_n36d70m.txt | tail -1
grep -a "measured\|FAIL" egj_s3fm.txt | cut -c1-90
echo CHAIN66_DONE > chain66_done.txt; echo CHAIN66_DONE
