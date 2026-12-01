#!/usr/bin/env bash
# Local chain (30 Nov ~09:15, NO training): two points Codex raised in round 194 about m5 @2420, FLIPPED law.
#  1. Posture under 30 ms delay at the top command. In the 3-seed posture test the worst seed of m5 dips 11.4 deg after the
#     launch (m3 7.7) and rolls 15.2 deg (m3 13.7), wheel distance 207.9 mm (m3 224.1). Three seeds, worst-of-three: measure
#     the same numbers per seed on the 36-seed dashes of both models.                     -> pa_dash.txt, pa_lat30.txt, pa_lat0.txt
#  2. Obstacle group on a second fresh bank, noise seeds 12-23, m3 and m5 side by side       -> egj_m5n2.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 2; waitfree
for k in 1 2 3; do scp -q $K posture_audit.py d1_meas.py mars@10.61.0.192:claude_stab/tools/ && break; sleep 10; done
C='$PWD/ckpt'; PY='~/venvs/dhav/bin/python'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/pa_m3 speed/d1/pa_m5 speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_KINDS=F XT_D1_NSEED=36 XT_JOBS=14 $PY -W ignore tools/d1_meas.py speed/d1 pa_m3=$C/pkg_m3_2380_c70/model_jit.pt pa_m5=$C/pkg_m5_2420_c70/model_jit.pt > speed/pa_dash.txt 2>&1; XT_PA_CASE=F__lat30 XT_PA_PER_SEED=1 $PY -W ignore tools/posture_audit.py speed/d1 pa_m3 pa_m5 > speed/pa_lat30.txt 2>&1; XT_PA_CASE=F__lat0 XT_PA_PER_SEED=1 $PY -W ignore tools/posture_audit.py speed/d1 pa_m3 pa_m5 > speed/pa_lat0.txt 2>&1; rm -rf speed/d1/pa_m3 speed/d1/pa_m5; echo PA_DONE >> speed/pa_lat0.txt; XT_SEEDS='12 13 14 15 16 17 18 19 20 21 22 23' bash tools/egj.sh m5n2 m5_2420=pkg_m5_2420_c70 m3_2380=pkg_m3_2380_c70\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 300); do mc "grep -qa 'PA_DONE' claude_stab/speed/pa_lat0.txt 2>/dev/null" && break; sleep 15; done
for f in pa_dash pa_lat30 pa_lat0; do mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1; done
grep -a "^delay\|^cruise" pa_dash.txt | cut -c1-150
echo pa >> chain106_stage.txt
f=egj_m5n2
for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
grep -a "measured \|EGJ_" $f.txt | cut -c1-110
echo $f >> chain106_stage.txt
echo CHAIN106_DONE > chain106_done.txt; echo CHAIN106_DONE
