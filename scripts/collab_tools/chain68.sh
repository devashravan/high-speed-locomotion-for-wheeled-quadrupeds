#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The team lead: "fix the high speed model make it stable at any cost".
# Under the organiser's braking law (motoring curve flipped) every model of ours touches wheels (front wheel into the
# same-side rear wheel) with delay and on 10 cm obstacles: the front knee extends past its no-load speed where no
# braking torque exists. No wrapper acting on the knee fixed it on 28 Nov. NEW IDEA: do not fight the fling, make the
# contact geometrically impossible: put the front and rear wheels in different lanes (front hips in, rear hips out), as
# animals do at speed. Wheel = cylinder r 86 mm, width 54 mm; today rear track - front track = 19 mm (9.5 mm a side).
#  1. 12-seed dashes at 0 / 30 ms, FLIPPED braking, base m2a @2590 (6.5 m/s)           -> ps_la.txt, la_dash.txt
#       lb base | l5 fh -.05 rh +.05 | l7 -.075 / +.075 | l10 -.10 / +.10 | lr15 rear +.15 only | lf15 front -.15 only
#       l10k = l10 + front knee lead cap .7 | lrev = the reverse (front out, rear in), to test the geometry reading
#  2. obstacle group x 3 noise seeds, FLIPPED braking, for lb l7 l10 lr15 l10k               -> egj_la.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
B=${XT_C68_BASE:-pkg_m2a_2590_c70}; T=${XT_C68_TAG:-la}
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
G="gate=5:6"
V="${T}b@$G ${T}5@$G,fh=-0.05,rh=0.05 ${T}7@$G,fh=-0.075,rh=0.075 ${T}10@$G,fh=-0.10,rh=0.10 ${T}r15@$G,rh=0.15 ${T}f15@$G,fh=-0.15 ${T}10k@$G,fh=-0.10,rh=0.10,fkc=0.7 ${T}rev@$G,fh=0.10,rh=-0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && rm -f LEG_BRAKE_DEFAULT; find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "dash batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$T.txt" > ps_$T.txt 2>&1
python ps_table.py ps_$T.txt | tee ${T}_dash.txt
grep -a "^delay" ps_$T.txt | cut -c1-175
grep -a "PS_FAIL\|Traceback\|Error" ps_$T.txt | head -3
waitfree
P="${T}b=pkg_ps_${T}b ${T}7=pkg_ps_${T}7 ${T}10=pkg_ps_${T}10 ${T}r15=pkg_ps_${T}r15 ${T}10k=pkg_ps_${T}10k"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2' bash tools/egj.sh $T $P\"" || { echo "obstacle batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_$T.txt" > egj_$T.txt 2>&1
grep -a "measured " egj_$T.txt | cut -c1-90
echo "self-collision fails per label:"; for L in ${T}b ${T}7 ${T}10 ${T}r15 ${T}10k; do echo "$L $(awk -v l="egj_${L}_nz" 'index($0,l){on=1;next} /measured/{on=0} on && /self-collision/{n++} END{print n+0}' egj_$T.txt)"; done
echo CHAIN68_DONE > chain68_done_$T.txt; echo CHAIN68_DONE
