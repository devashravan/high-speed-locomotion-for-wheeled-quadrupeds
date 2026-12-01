#!/usr/bin/env bash
# r14 (plan 36, Codex round 1): task Phase4-R14 (rl/r14_bc.py): r7t2's trainer with the r5 mid-speed band ended at 6.0,
# plus a per-delay top-speed teacher on straight settled rows with command >= 6.0 (blended to full at 6.5): 0 ms z13
# (front stroke 0.15 + rear stroke 0.20), 10 / 15 / 20 ms V3, 30 ms the anchor. Base = anchor = r9tb @89, seed 42 both
# arms; arm a: labels at the requested command; arm b: the same with the per-delay calibration $CAL (cap 0.15 m/s).
# Screens at 20 / 30 / 60 / 89 (dash, dash65, gain, launch, stand, track, obst); early stop at every screen: flat-dash
# contact / fall at 0 / 15 / 20 ms, clearance < $CLR at 0 / 15 / 20 ms (both commands), launch mu 0.2 < 0.385 m or
# > 15 deg, any new obstacle fall vs r9tb @89 (30 ms report-only). Full gate (both laws) + grass v2 + multi-seed + command sweep at 89 of each arm left.
# r14c (Codex round 3): obstacle / loaded-stop rows hold the anchor at XT_R14_HOLD_W (3) on all outputs; a new gate
# obstacle fall stops an arm only if it reproduces on seeds 3-8 (eval_critic/obst_recheck.py). Arms named by NA / NB.
# usage: NA=r14c NB=r14d bash scripts/rl_ownfast/r14_chain.sh <gpu a> <gpu b> <cal json> [seed a] [seed b] [jobs]
set -u
cd ~/arpit-rl-ownfast
GA=$1; GB=$2; CAL=$(realpath $3); SA=${4:-42}; SB=${5:-7}; J=${6:-24}; CLR=${CLR:-0.048}
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r9tb | tail -1); BB=$B/model_89.pt; V3=$HOME/arpit-rl-ownfast/ext/spd/v3.pt; Z13=$HOME/arpit-rl-ownfast/ext/z0/z13.pt
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=unused-r14 \
  XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R9_ANCHOR=$B/model_89.pt CUDA_DEVICE_ORDER=PCI_BUS_ID
L=logs/${NA:-r14a}_chain.log
echo "r14 start $(date) commit $(git rev-parse --short HEAD) teachers 0:$Z13 2,3,4:$V3 anchor/base $B cal $CAL seeds $SA/$SB" >> $L
touch logs/.${NA:-r14a}_start
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R14 XT_R5_HI=6.0 XT_R14_JITS=0:$Z13,2:$V3,3:$V3,4:$V3 \
  XT_R14_LO=6.0 XT_R14_FULL=6.5 XT_R14_W=3.0 XT_R14_CAP=0.15 XT_R14_HOLD_W=${HOLD_W:-3.0}
CUDA_VISIBLE_DEVICES=$GA XT_SEED=$SA XT_R14_CAL= bash scripts/rl_ownfast/r9t_train.sh $BB ${NA:-r14a} 4096 90 cuda:0 > logs/${NA:-r14a}.log 2>&1 &
TA=$!
CUDA_VISIBLE_DEVICES=$GB XT_SEED=$SB XT_R14_CAL=$CAL bash scripts/rl_ownfast/r9t_train.sh $BB ${NB:-r14b} 4096 90 cuda:0 > logs/${NB:-r14b}.log 2>&1 &
TB=$!
echo "started ${NA:-r14a} pid $TA (gpu $GA, seed $SA) ${NB:-r14b} pid $TB (gpu $GB, seed $SB) hold ${HOLD_W:-3.0}" >> $L
declare -A RUN PID=([${NA:-r14a}]=$TA [${NB:-r14b}]=$TB)
for RN in ${NA:-r14a} ${NB:-r14b}; do
  until RUN[$RN]=$(find $D -maxdepth 1 -type d -name "*_$RN" -newer logs/.${NA:-r14a}_start | sort | tail -1) && [ -n "${RUN[$RN]}" ]; do
    kill -0 ${PID[$RN]} 2>/dev/null || { echo "STOP: $RN exited before its run folder $(date)" >> $L; break; }; sleep 10
  done
  echo "$RN run ${RUN[$RN]}" >> $L
done
for N in 20 30 60 89; do
  for RN in ${NA:-r14a} ${NB:-r14b}; do
    R=${RUN[$RN]}; [ -n "$R" ] || continue
    until [ -f $R/model_${N}_jit.pt ] || ! kill -0 ${PID[$RN]} 2>/dev/null; do sleep 20; done
    sleep 5; [ -f $R/model_${N}_jit.pt ] || { echo "MISSING ${RN} model_${N}_jit.pt" >> $L; continue; }
    cp $B/deploy.yaml $R/deploy.yaml 2>/dev/null || cp $B/params/deploy.yaml $R/deploy.yaml
    $PY eval_critic/run_gate.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --laws flip --groups dash,dash65,gain,launch,stand,track,obst --jobs $J >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
    if ! XT_CHECK_HIP_DEG=15 XT_CHECK_CLR=$CLR XT_CHECK_LAT0=1 XT_CHECK_OBST=1 XT_CHECK_OBST_N=99 $PY eval_critic/r9s_check.py ${RN}_$N >> $L 2>&1 \
        || ! $PY eval_critic/obst_recheck.py ${RN}_$N $R/model_${N}_jit.pt r9tb_89 $J >> $L 2>&1; then
      kill ${PID[$RN]} 2>/dev/null; echo "STOPPED $RN at $N $(date)" >> $L; RUN[$RN]=""
    fi
  done
done
for RN in ${NA:-r14a} ${NB:-r14b}; do
  R=${RUN[$RN]}; [ -n "$R" ] && [ -f $R/model_89_jit.pt ] || continue
  $PY eval_critic/run_gate.py --policy $R/model_89_jit.pt --label ${RN}_89 --laws flip,plateau --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $R/model_89_jit.pt --label ${RN}_89 --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $R/model_89_jit.pt --label ${RN}_89 --mid --jobs $J >> $L 2>&1
  $PY eval_critic/run_cmdsweep.py --policy $R/model_89_jit.pt --label ${RN}_89 --lats 0,10,15,20 --jobs $J >> $L 2>&1
  echo "full ${RN}_89 done $(date)" >> $L
done
wait
echo "chain done $(date)" >> $L
