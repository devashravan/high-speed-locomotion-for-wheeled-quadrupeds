#!/usr/bin/env bash
# Mars side (28 Nov): motor-limit shares of packaged policies with the team lead's eval where they were never measured:
# launch from rest (first 2.5 s), uneven ground, stairs, 10 kg payload on flat and on uneven ground. Legs on the
# judge's dyno curve, wheels on the deploy line, no observation noise, no delay (this eval has no pushes).
# Usage: v1_verify.sh label=jit [label=jit ...]   -> speed/hs_measured/v1_<label>_<condition>/, table on stdout
cd $HOME/claude_stab || exit 1
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "disk low"; exit 1; }
n=$(pgrep -fc "eval_(scenario|policy)_dhav1w[.]py"); [ "$n" -eq 0 ] || { echo "evaluators already running: $n"; exit 1; }
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/evalhs/scripts XT_TRANS_WIN=2.5
PY=$HOME/venvs/dhav/bin/python; OUT=$PWD/speed/hs_measured; LABS=""
run() {  # <label> <condition> <eval args ...>
  local L=v1_$1_$2; shift 2; LABS="$LABS $L"; rm -rf $OUT/$L $OUT/$L.log
  ( cd evalhs && $PY scripts/eval_policy_dhav1w.py --label $L --axes forward --duration 10 --transient 3 \
      --leg-curve measured --out $OUT/$L "$@" > $OUT/$L.log 2>&1; echo "$L exit $?" >> $OUT/$L.log ) &
}
for a in "$@"; do
  lab=${a%%=*}; jit=${a#*=}; [ -f "$jit" ] || { echo "missing $jit"; exit 1; }
  md5sum $jit
  run $lab flat    --policy $jit --terrain flat   --vx 3.0 5.0 6.0 7.0
  run $lab uneven  --policy $jit --terrain uneven --vx 2.0 3.0 4.0
  run $lab stairs  --policy $jit --terrain stairs --vx 1.0 2.0
  run $lab pay10   --policy $jit --terrain flat   --vx 3.0 5.0 7.0 --payload-kg 10
  run $lab pay10un --policy $jit --terrain uneven --vx 2.0 3.0 --payload-kg 10
done
wait
for L in $LABS; do tail -1 $OUT/$L.log; grep -a "Traceback" $OUT/$L.log | head -1; done
$PY evalhs/over95_table.py speed/hs_measured $LABS
echo "LABELS $LABS"
df -Pm / | awk 'NR==2 {print $4 " MB free"}'
echo V1_DONE
