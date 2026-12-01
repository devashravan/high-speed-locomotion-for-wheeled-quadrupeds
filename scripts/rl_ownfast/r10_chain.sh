#!/usr/bin/env bash
# r10 (plan 33): football-ground field cohort from r9tb @89 (anchor r9tb @89), no teacher. Arms A (GPU $1) and B (GPU $2)
# get their settings from the env strings $ENV_A / $ENV_B and names $NA / $NB (defaults: round 2, r10k penalty w $W vs
# r10c control; round 3: NA=r10h ENV_A="XT_R10_W_KNEE=4 XT_R10_HOLD_W=3", NB=r10r ENV_B="... XT_R10_TURF_LEGS=0.5
# XT_R10_TURF_COLS=2,6").
# Screens at 20 / 30 / 60 / 89: flat gate groups (dash, dash65, gain, launch) + grass v2 turf / long subset (15 / 20 ms,
# seeds 0-1); early stop at 20 / 30 (eval_critic/r9s_check.py); full grass v2 + gate (both laws) at 89 of each arm.
# usage: bash scripts/rl_ownfast/r10_chain.sh <gpu k> <gpu c> <weight> [jobs]
set -u
cd ~/arpit-rl-ownfast
GK=$1; GC=$2; W=$3; J=${4:-24}
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r9tb | tail -1)
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt \
  CUDA_DEVICE_ORDER=PCI_BUS_ID XT_R10_JIT=
NA=${NA:-r10k}; NB=${NB:-r10c}; ENV_A=${ENV_A:-XT_R10_W_KNEE=$W}; ENV_B=${ENV_B:-XT_R10_W_KNEE=0}
L=logs/${NA}_chain.log
echo "$NA / $NB start $(date) commit $(git rev-parse --short HEAD) base $B weight $W" >> $L
touch logs/.${NA}_start
env CUDA_VISIBLE_DEVICES=$GK $ENV_A bash scripts/rl_ownfast/r10_train.sh $B/model_89.pt $NA 4096 90 cuda:0 > logs/$NA.log 2>&1 &
TK=$!
env CUDA_VISIBLE_DEVICES=$GC $ENV_B bash scripts/rl_ownfast/r10_train.sh $B/model_89.pt $NB 4096 90 cuda:0 > logs/$NB.log 2>&1 &
TC=$!
echo "started $NA pid $TK (gpu $GK: $ENV_A) $NB pid $TC (gpu $GC: $ENV_B)" >> $L
declare -A RUN PID=([$NA]=$TK [$NB]=$TC)
for RN in $NA $NB; do
  until RUN[$RN]=$(find $D -maxdepth 1 -type d -name "*_$RN" -newer logs/.${NA}_start | sort | tail -1) && [ -n "${RUN[$RN]}" ]; do
    kill -0 ${PID[$RN]} 2>/dev/null || { echo "STOP: $RN exited before its run folder $(date)" >> $L; break; }; sleep 10
  done
  echo "$RN run ${RUN[$RN]}" >> $L
done
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
for N in 20 30 60 89; do
  for RN in $NA $NB; do
    R=${RUN[$RN]}; [ -n "$R" ] || continue
    until [ -f $R/model_${N}_jit.pt ] || ! kill -0 ${PID[$RN]} 2>/dev/null; do sleep 20; done
    sleep 5; [ -f $R/model_${N}_jit.pt ] || { echo "MISSING ${RN} model_${N}_jit.pt" >> $L; continue; }
    cp $B/params/deploy.yaml $R/deploy.yaml 2>/dev/null || cp $B/deploy.yaml $R/deploy.yaml
    $PY eval_critic/run_gate.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --laws flip --groups dash,dash65,gain,launch --jobs $J >> $L 2>&1
    $PY eval_critic/run_grass_battery.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --jobs $J $SUB >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
    if { [ $N = 20 ] || [ $N = 30 ]; } && ! XT_CHECK_HIP_DEG=${XT_CHECK_HIP_DEG:-0} XT_CHECK_CLR=${XT_CHECK_CLR:-0.050} $PY eval_critic/r9s_check.py ${RN}_$N >> $L 2>&1; then
      kill ${PID[$RN]} 2>/dev/null; echo "STOPPED $RN at $N $(date)" >> $L; RUN[$RN]=""
    fi
  done
done
for RN in $NA $NB; do
  R=${RUN[$RN]}; [ -n "$R" ] && [ -f $R/model_89_jit.pt ] || continue
  $PY eval_critic/run_grass_battery.py --policy $R/model_89_jit.pt --label ${RN}_89 --jobs $J >> $L 2>&1
  $PY eval_critic/run_gate.py --policy $R/model_89_jit.pt --label ${RN}_89 --laws flip,plateau --jobs $J >> $L 2>&1
  echo "full ${RN}_89 done $(date)" >> $L
done
wait
echo "chain done $(date)" >> $L
