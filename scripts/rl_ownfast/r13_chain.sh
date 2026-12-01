#!/usr/bin/env bash
# r13 (plan 35, Codex round 2): r12's recipe on task Phase4-R13 (rl/r13_bc.py): sprint rows weight 3, rows where V3
# changes the target 3 -> 9 over the blend. Anchor r9tb @89, seed 42 both arms; arm a starts from r13a @89 (second
# stage on V3), arm b from r9tb @89. Screens at 20 / 30 / 60 / 89 (dash, dash65 incl. 30 ms, gain, launch, stand,
# track); early stop at 20 / 30 / 60 / 89 screens (flat-dash contact / fall, clearance < $CLR at 15 / 20 ms or at 30 ms < $CLR30
# (cmd 7) / $CLR30_65 (cmd 6.5), launch mu 0.2 < 0.385 m or > 15 deg); full gate (both laws) + grass v2 + multi-seed at 89 of each arm left.
# usage: bash scripts/rl_ownfast/r13_chain.sh <gpu a> <gpu b> <teacher jit> [seed a] [seed b] [jobs]
set -u
cd ~/arpit-rl-ownfast
GA=$1; GB=$2; TJ=$(realpath $3); SA=${4:-42}; SB=${5:-7}; J=${6:-24}; CLR=${CLR:-0.048}; CLR30=${CLR30:-0.040}; CLR30_65=${CLR30_65:-0.030}
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r9tb | tail -1); BA=$(ls -d $D/*_r12a | tail -1)/model_89.pt; BB=$B/model_89.pt
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=$TJ \
  XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R9_ANCHOR=$B/model_89.pt CUDA_DEVICE_ORDER=PCI_BUS_ID
L=logs/r13_chain.log
echo "r13 start $(date) commit $(git rev-parse --short HEAD) teacher $TJ anchor $B bases $BA / $BB seeds $SA/$SB" >> $L
touch logs/.r13_start
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R13 XT_R13_ACT_X=3.0 XT_R13_THR=0.01
CUDA_VISIBLE_DEVICES=$GA XT_SEED=$SA XT_R9_W=3.0 bash scripts/rl_ownfast/r9t_train.sh $BA r13a 4096 90 cuda:0 > logs/r13a.log 2>&1 &
TA=$!
CUDA_VISIBLE_DEVICES=$GB XT_SEED=$SB XT_R9_W=3.0 bash scripts/rl_ownfast/r9t_train.sh $BB r13b 4096 90 cuda:0 > logs/r13b.log 2>&1 &
TB=$!
echo "started r13a pid $TA (gpu $GA, seed $SA) r13b pid $TB (gpu $GB, seed $SB)" >> $L
declare -A RUN PID=([r13a]=$TA [r13b]=$TB)
for RN in r13a r13b; do
  until RUN[$RN]=$(find $D -maxdepth 1 -type d -name "*_$RN" -newer logs/.r13_start | sort | tail -1) && [ -n "${RUN[$RN]}" ]; do
    kill -0 ${PID[$RN]} 2>/dev/null || { echo "STOP: $RN exited before its run folder $(date)" >> $L; break; }; sleep 10
  done
  echo "$RN run ${RUN[$RN]}" >> $L
done
for N in 20 30 60 89; do
  for RN in r13a r13b; do
    R=${RUN[$RN]}; [ -n "$R" ] || continue
    until [ -f $R/model_${N}_jit.pt ] || ! kill -0 ${PID[$RN]} 2>/dev/null; do sleep 20; done
    sleep 5; [ -f $R/model_${N}_jit.pt ] || { echo "MISSING ${RN} model_${N}_jit.pt" >> $L; continue; }
    cp $B/deploy.yaml $R/deploy.yaml 2>/dev/null || cp $B/params/deploy.yaml $R/deploy.yaml
    $PY eval_critic/run_gate.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --laws flip --groups dash,dash65,gain,launch,stand,track --jobs $J >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
    if ! XT_CHECK_HIP_DEG=15 XT_CHECK_CLR=$CLR XT_CHECK_CLR30=$CLR30 XT_CHECK_CLR30_65=$CLR30_65 $PY eval_critic/r9s_check.py ${RN}_$N >> $L 2>&1; then
      kill ${PID[$RN]} 2>/dev/null; echo "STOPPED $RN at $N $(date)" >> $L; RUN[$RN]=""
    fi
  done
done
for RN in r13a r13b; do
  R=${RUN[$RN]}; [ -n "$R" ] && [ -f $R/model_89_jit.pt ] || continue
  $PY eval_critic/run_gate.py --policy $R/model_89_jit.pt --label ${RN}_89 --laws flip,plateau --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $R/model_89_jit.pt --label ${RN}_89 --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $R/model_89_jit.pt --label ${RN}_89 --mid --jobs $J >> $L 2>&1
  echo "full ${RN}_89 done $(date)" >> $L
done
wait
echo "chain done $(date)" >> $L
