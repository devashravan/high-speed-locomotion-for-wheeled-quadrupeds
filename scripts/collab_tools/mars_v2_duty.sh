#!/usr/bin/env bash
# Mars side (28 Nov): the judges' battery (measured leg law, observation noise on, noise seed 0) with the motor-limit
# logging switched on (XT_EVAL_DUTY=1, tools/patch_duty.py), for each given policy, one battery at a time.
# Usage: v2_duty.sh label=jit [label=jit ...]     Out: speed/v2_duty.txt   (runs in tmux claude_v2)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
OUT=$H/speed/v2_duty.txt; : > $OUT
free_mb() { df -Pm / | awk 'NR==2 {print $4}'; }
[ "$(free_mb)" -ge 600 ] || { echo "V2_FAIL only $(free_mb) MB free" >> $OUT; exit 1; }
[ "$(grep -c XARGS tools/deva_sweep.sh)" -ge 1 ] || { echo "V2_FAIL deva_sweep.sh has no XARGS" >> $OUT; exit 1; }
$PY tools/patch_duty.py rith/scripts/eval_scenario_dhav1w.py >> $OUT 2>&1 || { echo "V2_FAIL patch" >> $OUT; exit 1; }
$PY -m py_compile rith/scripts/eval_scenario_dhav1w.py || { echo "V2_FAIL syntax" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
LABS=""
for a in "$@"; do
  L=v2_${a%%=*}; J=${a#*=}; [ -f "$J" ] || { echo "V2_FAIL missing $J" >> $OUT; exit 1; }
  D=speed/deva_sweep/${L}_nz0_measured; LABS="$LABS ${L}_nz0_measured"
  echo "=== $(date +%H:%M) $L" >> $OUT
  if [ ! -f $D/summary.csv ]; then
    rm -rf $D
    XT_EVAL_DUTY=1 XARGS="--obs-noise 1 --noise-seed 0 --no-timeseries" LAW=measured bash tools/deva_sweep.sh ${L}_nz0 $J 14
    find $D -name "run.log" -type f -delete
  fi
  $PY tools/sweep93.py speed/deva_sweep ${L}_nz0_measured >> $OUT 2>&1
  echo "duty files: $(find $D -name duty.npz | wc -l)" >> $OUT
done
$PY tools/duty_table.py speed/deva_sweep $LABS >> $OUT 2>&1
echo "$(free_mb) MB free" >> $OUT
echo "V2_DONE $(date +%H:%M)" >> $OUT
