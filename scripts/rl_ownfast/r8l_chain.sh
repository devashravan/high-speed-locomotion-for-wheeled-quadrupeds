#!/usr/bin/env bash
# r8l (agreed plan, plans/rl_ownfast/28_slope_legs_discussion.md): Stage 0 baselines, then Stage 1 two arms in parallel.
#   Stage 0 (CPU): plateau-law gate of r7t2 @70 and r8s @89 (flip exists); slope battery screen of both, held-out
#            confirm set of r7t2 @70 (plateau + flip). Any evaluation error stops the chain before training.
#   Stage 1: common arm on GPU $1, leg arm on GPU $2, both from r7t2 @70, seed 42, 90 updates; then the slope battery
#            screen of each arm at updates 30 / 60 / 89 (bound to the run folders this chain created).
# usage (server, repo root): bash scripts/rl_ownfast/r8l_chain.sh <gpu common> <gpu leg> [jobs]
set -u
cd ~/arpit-rl-ownfast
GC=$1; GL=$2; J=${3:-30}
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1); S=$(ls -d $D/*_r8s | tail -1)
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt CUDA_DEVICE_ORDER=PCI_BUS_ID
L=logs/r8l_chain.log
die() { echo "STOP: $* $(date)" >> $L; exit 1; }
gate() {   # run_gate.py prints "ERROR <law> <case>" for a failed case and exits 0
  local tmp; tmp=$(mktemp)
  $PY eval_critic/run_gate.py "$@" > $tmp 2>&1; local rc=$?
  cat $tmp >> $L
  [ $rc -eq 0 ] && ! grep -q "^ERROR" $tmp; local ok=$?; rm -f $tmp; return $ok
}
echo "stage 0 start $(date) commit $(git rev-parse --short HEAD)" >> $L
gate --policy $B/model_70_jit.pt --label r7t2_70 --laws plateau --jobs $J || die "gate r7t2_70 plateau"
gate --policy $S/model_89_jit.pt --label r8s_89 --laws plateau --jobs $J || die "gate r8s_89 plateau"
for a in "$B/model_70_jit.pt r7t2_70 screen flip" "$S/model_89_jit.pt r8s_89 screen flip" "$B/model_70_jit.pt r7t2_70 confirm plateau,flip"; do
  set -- $a
  $PY eval_critic/run_slope_battery.py --policy $1 --label $2 --set $3 --laws $4 --jobs $J >> $L 2>&1 || die "battery $2 $3"
done
echo "stage 0 done $(date)" >> $L

# ---- Stage 1: arms (same seed, same base) ----
touch logs/.r8l_start
CUDA_VISIBLE_DEVICES=$GC XT_R8L_POSE=1.0 XT_R8L_BC_LEG=0.25 \
  bash scripts/rl_ownfast/r8l_train.sh $B/model_70.pt r8lc 4096 90 cuda:0 > logs/r8lc.log 2>&1 &
TC=$!
CUDA_VISIBLE_DEVICES=$GL XT_R8L_POSE=0.25 XT_R8L_BC_LEG=0.05 \
  bash scripts/rl_ownfast/r8l_train.sh $B/model_70.pt r8ll 4096 90 cuda:0 > logs/r8ll.log 2>&1 &
TL=$!
echo "stage 1 started $(date) common pid $TC (gpu $GC) leg pid $TL (gpu $GL)" >> $L
declare -A RUN PID=([r8lc]=$TC [r8ll]=$TL)
for RN in r8lc r8ll; do      # the run folder this chain created (newer than the marker)
  until RUN[$RN]=$(find $D -maxdepth 1 -type d -name "*_$RN" -newer logs/.r8l_start | sort | tail -1) && [ -n "${RUN[$RN]}" ]; do
    kill -0 ${PID[$RN]} 2>/dev/null || die "$RN exited before creating its run folder"; sleep 10
  done
  echo "$RN run ${RUN[$RN]}" >> $L
done
for N in 30 60 89; do
  for RN in r8lc r8ll; do
    R=${RUN[$RN]}
    until [ -f $R/model_${N}_jit.pt ] || ! kill -0 ${PID[$RN]} 2>/dev/null; do sleep 20; done
    sleep 5; [ -f $R/model_${N}_jit.pt ] || { echo "MISSING ${RN} model_${N}_jit.pt (run ended)" >> $L; continue; }
    if $PY eval_critic/run_slope_battery.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --set screen --jobs $J >> $L 2>&1; then
      echo "screen ${RN}_$N ok $(date)" >> $L
    else
      echo "screen ${RN}_$N FAILED $(date)" >> $L
    fi
  done
done
wait $TC; echo "r8lc exit $? $(date)" >> $L
wait $TL; echo "r8ll exit $? $(date)" >> $L
echo "chain done $(date)" >> $L
