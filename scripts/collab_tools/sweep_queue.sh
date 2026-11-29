#!/usr/bin/env bash
# Mars CPU (GPT round 78): the team eval (team sweep, both laws) on every saved label of the given runs, one at a time, scored on
# the 93 in-envelope cases (tools/sweep93.py). Waits for the tmux session in $WAIT (if any) first.
# Usage: sweep_queue.sh <jobs> <run_suffix>:<label,label,...> [...]
# Out: speed/deva_sweep/<suffix>_<label>[_measured]/ and one block per policy in speed/sweep93_gate.txt (mirrored to GPT)
set -u
J=$1; shift
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; G=$H/speed/sweep93_gate.txt; touch $G
cd $H
if [ -n "${WAIT:-}" ]; then while tmux has-session -t "$WAIT" 2>/dev/null; do sleep 20; done; fi
for spec in "$@"; do
  RUN=${spec%%:*}; for N in $(echo ${spec#*:} | tr ',' ' '); do
    while true; do
      R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RUN 2>/dev/null | tail -1)
      [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      grep -q "$RUN exit" $RUN.log 2>/dev/null && { echo "skip $RUN $N (run ended)" >> $G; continue 2; }
      sleep 30
    done
    L=${RUN}_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
    LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt $J
    # linear law dropped (24 Nov: xTerra confirmed the judge uses the measured dyno graph)
    { echo "=== $(date +%H:%M) $L"; $PY tools/sweep93.py speed/deva_sweep ${L}_measured; } >> $G 2>&1
  done
done
echo SWEEPQ_DONE >> $G
