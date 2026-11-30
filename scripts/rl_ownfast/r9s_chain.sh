#!/usr/bin/env bash
# r9s (plan 30): two arms from r7t2 @70 with the same sprint teacher, row weight 1 (GPU $1) and 3 (GPU $2); screens at
# updates 20 / 30 / 60 / 89 (dash, dash65, gain, launch; flip law); early stop at 20 / 30 by eval_critic/r9s_check.py; full gate
# (both laws) at 89 of every arm still running.
# usage (server, repo root): bash scripts/rl_ownfast/r9s_chain.sh <gpu w1> <gpu w3> <teacher jit> [jobs]
set -u
cd ~/arpit-rl-ownfast
GA=$1; GB=$2; TJ=$(realpath $3); J=${4:-24}
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=$TJ CUDA_DEVICE_ORDER=PCI_BUS_ID
L=logs/r9s_chain.log
echo "r9s start $(date) commit $(git rev-parse --short HEAD) teacher $TJ" >> $L
touch logs/.r9s_start
CUDA_VISIBLE_DEVICES=$GA XT_R9_W=1.0 bash scripts/rl_ownfast/r9s_train.sh $B/model_70.pt r9sa 4096 90 cuda:0 > logs/r9sa.log 2>&1 &
TA=$!
CUDA_VISIBLE_DEVICES=$GB XT_R9_W=3.0 bash scripts/rl_ownfast/r9s_train.sh $B/model_70.pt r9sb 4096 90 cuda:0 > logs/r9sb.log 2>&1 &
TB=$!
echo "started r9sa pid $TA (gpu $GA, w 1) r9sb pid $TB (gpu $GB, w 3)" >> $L
declare -A RUN PID=([r9sa]=$TA [r9sb]=$TB)
for RN in r9sa r9sb; do
  until RUN[$RN]=$(find $D -maxdepth 1 -type d -name "*_$RN" -newer logs/.r9s_start | sort | tail -1) && [ -n "${RUN[$RN]}" ]; do
    kill -0 ${PID[$RN]} 2>/dev/null || { echo "STOP: $RN exited before its run folder $(date)" >> $L; break; }; sleep 10
  done
  echo "$RN run ${RUN[$RN]}" >> $L
done
for N in 20 30 60 89; do
  for RN in r9sa r9sb; do
    R=${RUN[$RN]}; [ -n "$R" ] || continue
    until [ -f $R/model_${N}_jit.pt ] || ! kill -0 ${PID[$RN]} 2>/dev/null; do sleep 20; done
    sleep 5; [ -f $R/model_${N}_jit.pt ] || { echo "MISSING ${RN} model_${N}_jit.pt" >> $L; continue; }
    cp $B/params/deploy.yaml $R/deploy.yaml 2>/dev/null || true
    $PY eval_critic/run_gate.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --laws flip --groups dash,dash65,gain,launch --jobs $J >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
    if { [ $N = 20 ] || [ $N = 30 ]; } && ! $PY eval_critic/r9s_check.py ${RN}_$N >> $L 2>&1; then
      kill ${PID[$RN]} 2>/dev/null; echo "STOPPED $RN at $N $(date)" >> $L; RUN[$RN]=""
    fi
  done
done
for RN in r9sa r9sb; do
  R=${RUN[$RN]}; [ -n "$R" ] && [ -f $R/model_89_jit.pt ] || continue
  $PY eval_critic/run_gate.py --policy $R/model_89_jit.pt --label ${RN}_89 --laws flip,plateau --jobs $J >> $L 2>&1
  echo "gate ${RN}_89 done $(date)" >> $L
done
wait
echo "chain done $(date)" >> $L
