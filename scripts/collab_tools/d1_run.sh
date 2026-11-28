#!/usr/bin/env bash
# Objective D step 1 on Mars (measurement only): b1d_1076 against its parent a1e_919.
#   d1_meas.py   turning with forward speed, straight, lateral, speed tracking, 12-seed dashes at 0 / 30 ms
#   posture_audit.py on the tracking runs (wheel offsets, dip, tracks, hips per command)
#   speed_sweep.py   ascending / descending command staircases (2.5 ... 6)
#   yaw_trans.py     turn start / stop, reversal, turn <-> drive transitions
# Out: speed/d1_step1.txt. At most 16 evaluator processes at any time (the tools run one after another).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/d1_step1.txt; : > $OUT
A=$C/pkg_b1d_1076_c70/model_jit.pt; B=$C/pkg_a1e_919_c70/model_jit.pt
[ -f $A ] && [ -f $B ] || { echo "D1_FAIL missing package ($A / $B)" >> $OUT; exit 1; }
echo "command limits in deploy.yaml (1076 | 919):" >> $OUT
for P in $C/pkg_b1d_1076_c70 $C/pkg_a1e_919_c70; do grep -A12 "twist_command\|lin_vel_x:" $P/params/deploy.yaml | grep -A2 "lin_vel_x:\|lin_vel_y:\|ang_vel_z:" | tr -s " \n" " " >> $OUT; echo >> $OUT; done
echo "=== $(date +%H:%M) d1_meas" >> $OUT
XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 b1d_1076=$A a1e_919=$B >> $OUT 2>&1
echo "=== $(date +%H:%M) posture on the tracking runs" >> $OUT
XT_PA_CASE=T__ $PY -W ignore tools/posture_audit.py speed/d1 >> $OUT 2>&1
echo "=== $(date +%H:%M) command staircases (speed_sweep.py)" >> $OUT
$PY -W ignore tools/speed_sweep.py speed/d1_sweep b1d_1076=$A a1e_919=$B >> $OUT 2>&1
echo "=== $(date +%H:%M) turn transitions (yaw_trans.py)" >> $OUT
$PY -W ignore tools/yaw_trans.py speed/d1_trans b1d_1076=$A a1e_919=$B >> $OUT 2>&1
find speed/d1 -name "*.log" -size -300k -delete
df -h / | tail -1 >> $OUT
echo "D1_DONE $(date +%H:%M)" >> $OUT
