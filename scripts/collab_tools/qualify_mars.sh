#!/usr/bin/env bash
# Mars (CPU): the qualification of a challenger against Stab2-250 (gates of Codex round 54), one policy package
# at the 6.0 forward limit:
#   1. the full team sweep (114 runs) on the measured law and on the linear law;
#   2. tools/ps_suite.sh on the measured law (32 cases, no heading hold);
#   3. the tracking table (16 cases, measured law);
#   4. standing 100 m at command 6.0, measured law, yaw-only heading hold, seeds 0-2.
# Usage: qualify_mars.sh <label> <package dir with model_*_jit.pt and params/> [jobs] [tmux session to wait for]
# Out: ~/claude_stab/speed/qual_<label>.txt (dash + tracking), speed/deva_sweep/<label>{,_measured}/summary.md,
#      speed/psM_<label>.txt
set -u
H=$HOME/claude_stab; cd $H; S=$H/speed; T=$H/tools; PY=$HOME/venvs/dhav/bin/python
L="$1"; P="$2"; J="${3:-12}"; W="${4:-}"
if [ -n "$W" ]; then while tmux has-session -t "$W" 2>/dev/null; do sleep 10; done; fi
JIT=$(ls $P/model*_jit.pt | head -1)
OUT=$S/qual_$L.txt; : > $OUT
for s in 0 1 2; do
  o=$S/qd_${L}_$s; rm -rf $o $o.log
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$JIT" --name d --out "$o" --cmd-vel 6.0 0 0 --distance 100 --seed $s \
      --heading-hold heading --leg-curve measured --no-plot > "$o.log" 2>&1 ) &
done
wait
{ echo "=== dash, measured law, heading hold, seeds 0-2"; $PY $T/clearance_table.py $S/qd_${L}_0 $S/qd_${L}_1 $S/qd_${L}_2
  echo "=== tracking table"; bash $T/track_eval.sh --jit q_$L "$JIT"; } >> $OUT 2>&1
[ -s $S/psM_$L.txt ] || PS_LAW=measured PS_PY=$PY PS_RITH=$H/rith bash $T/ps_suite.sh "$JIT" $S/psM_$L 6.0 $J > $S/psM_$L.txt 2>&1
if [ -z "${QUAL_SKIP_SWEEP:-}" ]; then      # the donor's two sweeps exist already (stab2_250, stab2_250_measured)
  LAW=measured bash $T/deva_sweep.sh ${L}_full "$JIT" $J
  bash $T/deva_sweep.sh ${L}_full "$JIT" $J
fi
echo "QUAL_DONE $L" >> $OUT
