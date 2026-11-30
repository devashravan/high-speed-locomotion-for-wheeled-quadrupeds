#!/usr/bin/env bash
# r9t (plan 30, round 2): r7t2's trainer + the sprint teacher (weight 3), anchor r7t2 @70; arm r9ta from r7t2 @70 (GPU $1),
# arm r9tb from <base b> (GPU $2, e.g. r9tb @89); screens at
# updates 20 / 30 / 60 / 89 (dash, dash65, gain, launch; flip law); early stop at 20 / 30 by eval_critic/r9s_check.py; full gate
# (both laws) at 89 of every arm still running.
# usage (server, repo root): bash scripts/rl_ownfast/r9t_chain.sh <gpu a> <gpu b> <teacher jit> <base b .pt> [jobs]
set -u
cd ~/arpit-rl-ownfast
GA=$1; GB=$2; TJ=$(realpath $3); BB=$(realpath $4); J=${5:-24}
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=$TJ \
  XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R9_ANCHOR=$B/model_70.pt CUDA_DEVICE_ORDER=PCI_BUS_ID
L=logs/r9t_chain.log
echo "r9t start $(date) commit $(git rev-parse --short HEAD) teacher $TJ" >> $L
touch logs/.r9t_start
CUDA_VISIBLE_DEVICES=$GA XT_R9_W=3.0 bash scripts/rl_ownfast/r9t_train.sh $B/model_70.pt r9ta 4096 90 cuda:0 > logs/r9ta.log 2>&1 &
TA=$!
CUDA_VISIBLE_DEVICES=$GB XT_R9_W=3.0 bash scripts/rl_ownfast/r9t_train.sh $BB r9tb 4096 90 cuda:0 > logs/r9tb.log 2>&1 &
TB=$!
echo "started r9ta pid $TA (gpu $GA, base r7t2 @70) r9tb pid $TB (gpu $GB, base $BB)" >> $L
declare -A RUN PID=([r9ta]=$TA [r9tb]=$TB)
for RN in r9ta r9tb; do
  until RUN[$RN]=$(find $D -maxdepth 1 -type d -name "*_$RN" -newer logs/.r9t_start | sort | tail -1) && [ -n "${RUN[$RN]}" ]; do
    kill -0 ${PID[$RN]} 2>/dev/null || { echo "STOP: $RN exited before its run folder $(date)" >> $L; break; }; sleep 10
  done
  echo "$RN run ${RUN[$RN]}" >> $L
done
for N in 20 30 60 89; do
  for RN in r9ta r9tb; do
    R=${RUN[$RN]}; [ -n "$R" ] || continue
    until [ -f $R/model_${N}_jit.pt ] || ! kill -0 ${PID[$RN]} 2>/dev/null; do sleep 20; done
    sleep 5; [ -f $R/model_${N}_jit.pt ] || { echo "MISSING ${RN} model_${N}_jit.pt" >> $L; continue; }
    cp $B/params/deploy.yaml $R/deploy.yaml 2>/dev/null || true
    $PY eval_critic/run_gate.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --laws flip --groups dash,dash65,gain,launch --jobs $J >> $L 2>&1
    if [ $N = 30 ] || [ $N = 89 ]; then     # Codex round 2: the three r9s edge cases under both laws
      $PY eval_critic/run_gate.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --laws flip,plateau --cases kp1.2_lat30,stop_c_pp_v5,slope30_10kg --jobs $J >> $L 2>&1
    fi
    echo "screen ${RN}_$N done $(date)" >> $L
    if { [ $N = 20 ] || [ $N = 30 ]; } && ! $PY eval_critic/r9s_check.py ${RN}_$N >> $L 2>&1; then
      kill ${PID[$RN]} 2>/dev/null; echo "STOPPED $RN at $N $(date)" >> $L; RUN[$RN]=""
    fi
  done
done
for RN in r9ta r9tb; do
  R=${RUN[$RN]}; [ -n "$R" ] && [ -f $R/model_89_jit.pt ] || continue
  $PY eval_critic/run_gate.py --policy $R/model_89_jit.pt --label ${RN}_89 --laws flip,plateau --jobs $J >> $L 2>&1
  echo "gate ${RN}_89 done $(date)" >> $L
done
wait
echo "chain done $(date)" >> $L
