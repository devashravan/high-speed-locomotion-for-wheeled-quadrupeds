#!/usr/bin/env bash
# Plan 47 screens (6 Dec 2026). For each "<run>:<ckpt list>" in $ARMS (checkpoint numbers continue m38a's, 7595 + N):
# when the JIT appears, run_limits on the plan 47 screen set (delay, payload, stops, the 120 random robots, soft ground,
# uneven ground). After the run's TRAIN_EXIT, the full battery on its newest checkpoint: every run_limits axis, the
# four-plant dashes, the gate (flip), grass, multi-seed and the slope screen. Labels <run>_<ckpt>.
# Disk guard: before every battery, if less than 1.5 GB of quota is left, delete the timeseries (not the metrics) of
# the screen-only teachers that failed plan 47 and of the plan 43 / 44 arms (summarised in their results files).
# Log logs/p47_screen_train.log, marker P47_SCREENS_DONE.
#   ARMS="p47a:7650,7700 p47b:7625,7650 ..." bash scripts/rl_ownfast/p47_screen.sh [jobs per arm]
set -u
cd ~/arpit-rl-ownfast
PY=$HOME/.conda/envs/dhav/bin/python; J=${1:-8}; L=${L:-logs/p47_screen_train.log}
D=logs/him_rsl_rl/mjlab/dhav1w/highspeed
DEP=runs/m38a_7595/deploy.yaml
SCREEN=${SCREEN:-lat,pl@,stop@,mc,soft@,uneven@}
echo "p47 screen start $(date) commit $(git rev-parse --short HEAD) arms $ARMS" >> $L
disk_guard() {
  local free
  free=$(quota | tail -1 | awk '{print $3-$2}')
  [ "${free:-0}" -ge 1500000 ] && return
  echo "disk guard: ${free} KB free, removing timeseries of failed / superseded arms $(date)" >> $L
  for d in analysis/limits/m38a_wv3 analysis/limits/m38a_wv4 analysis/limits/m38a_wv6 analysis/limits/m38a_f6r0.25 \
           analysis/limits/r43* analysis/limits/r44*; do
    [ -d "$d" ] && find "$d" -name timeseries.npz -delete
  done
}
run_arm() {
  local RN=$1 CKS=$2 R=""
  until R=$(ls -d $D/*_$RN 2>/dev/null | grep -v smoke | tail -1) && [ -n "$R" ]; do sleep 30; done
  for N in ${CKS//,/ }; do
    until [ -f $R/model_${N}_jit.pt ] || ! tmux has-session -t "=arpit_$RN" 2>/dev/null; do sleep 30; done
    sleep 10
    [ -f $R/model_${N}_jit.pt ] || { echo "MISSING $RN $N" >> $L; continue; }
    cp $DEP $R/deploy.yaml
    disk_guard
    $PY eval_critic/run_limits.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --groups $SCREEN --jobs $J >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
  done
  while tmux has-session -t "=arpit_$RN" 2>/dev/null; do sleep 30; done
  P=$(ls $R/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1/' | sort -n | tail -1)
  [ "$P" -ge ${MIN_FINAL:-7790} ] || { echo "TRAIN INCOMPLETE $RN (last $P)" >> $L; return; }
  cp $DEP $R/deploy.yaml
  LB=${RN}_$P; P=$R/model_${P}_jit.pt
  disk_guard
  $PY eval_critic/run_limits.py --policy $P --label $LB --groups lat,olat@,kp@,kd@,vnl@,legtq@,pl@,stop@,soft@,roll@,mu@,push@,uneven@,blocks@,step@,slope@,turn@,rand@,cmd@,noise@,bias@,gyro@,tilt@,spread@,side@,wheelW@,drv@,goal@,goalm@,mc --jobs $J >> $L 2>&1
  $PY eval_critic/run_sim2real.py --policy $P --label $LB --groups w_ --jobs $J >> $L 2>&1
  $PY eval_critic/run_gate.py --policy $P --label $LB --laws flip --jobs $J >> $L 2>&1
  disk_guard
  $PY eval_critic/run_grass_battery.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $P --label $LB --mid --jobs $J >> $L 2>&1
  # lean (6 Dec): the slope battery only at final promotion (SLOPE=1); the gate and run_limits keep slope cells
  [ "${SLOPE:-0}" = 1 ] && $PY eval_critic/run_slope_battery.py --policy $P --label $LB --set screen --jobs $J >> $L 2>&1
  echo "final ${LB} done $(date)" >> $L
}
for A in $ARMS; do run_arm ${A%%:*} ${A#*:} & done
wait
echo "P47_SCREENS_DONE $(date)" >> $L
