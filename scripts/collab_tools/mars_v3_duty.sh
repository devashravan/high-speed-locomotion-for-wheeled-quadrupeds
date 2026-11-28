#!/usr/bin/env bash
# Mars side (28 Nov): the judges' battery (measured leg law, observation noise on) with the motor-limit logging on
# (XT_EVAL_DUTY=1; tools/patch_duty.py + patch_duty2.py), noise seeds XT_SEEDS (default "0 1 2"), for each given policy,
# ONE battery at a time. Then the limit table, and the paired cost of transport of the first policy against the second.
# Usage: v3_duty.sh label=jit [label=jit]     Out: speed/v3_duty.txt   (runs in tmux claude_v3)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
OUT=$H/speed/v3_duty.txt; : > $OUT
SEEDS=${XT_SEEDS:-0 1 2}
free_mb() { df -Pm / | awk 'NR==2 {print $4}'; }
[ "$(free_mb)" -ge 600 ] || { echo "V3_FAIL only $(free_mb) MB free" >> $OUT; exit 1; }
[ "$(grep -c XARGS tools/deva_sweep.sh)" -ge 1 ] || { echo "V3_FAIL deva_sweep.sh has no XARGS" >> $OUT; exit 1; }
$PY tools/patch_duty.py rith/scripts/eval_scenario_dhav1w.py >> $OUT 2>&1 || { echo "V3_FAIL patch" >> $OUT; exit 1; }
$PY tools/patch_duty2.py rith/scripts/eval_scenario_dhav1w.py >> $OUT 2>&1 || { echo "V3_FAIL patch 2" >> $OUT; exit 1; }
$PY -m py_compile rith/scripts/eval_scenario_dhav1w.py || { echo "V3_FAIL syntax" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
ALL=""; FIRST=""
for ns in $SEEDS; do
  PAIR=""
  for a in "$@"; do
    L=v3_${a%%=*}; J=${a#*=}; [ -f "$J" ] || { echo "V3_FAIL missing $J" >> $OUT; exit 1; }
    T=${L}_nz${ns}_measured; D=speed/deva_sweep/$T; ALL="$ALL $T"; PAIR="$PAIR $T"
    echo "=== $(date +%H:%M) $T" >> $OUT
    if [ ! -f $D/summary.csv ]; then
      [ "$(free_mb)" -ge 600 ] || { echo "V3_FAIL only $(free_mb) MB free" >> $OUT; exit 1; }
      rm -rf $D
      XT_EVAL_DUTY=1 XARGS="--obs-noise 1 --noise-seed $ns --no-timeseries" LAW=measured bash tools/deva_sweep.sh ${L}_nz$ns $J 14
      find $D -name "run.log" -type f -delete
    fi
    $PY tools/sweep93.py speed/deva_sweep $T >> $OUT 2>&1
  done
  [ $# -ge 2 ] && $PY tools/cot_pair.py speed/deva_sweep $PAIR >> $OUT 2>&1
done
$PY tools/duty_table.py speed/deva_sweep $ALL >> $OUT 2>&1
echo "$(free_mb) MB free" >> $OUT
echo "V3_DONE $(date +%H:%M)" >> $OUT
