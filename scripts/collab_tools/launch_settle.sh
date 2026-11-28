#!/usr/bin/env bash
# Mars: forward-high 10 kg stand-then-launch in the evaluator at settle 0.02 / 1 / 3 s and commands 5 / 6 (ChatGPT 11b gates).
# Usage: launch_settle.sh <out tag> <policy jit (absolute path)>   -> prints settle_sum.py lines
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/lset_$1; J=$2; mkdir -p $O
for st in 0.02 1.0 3.0; do
  for c in 5 6; do
    ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
        scripts/eval_scenario_dhav1w.py --policy "$J" --name f --out $O/s${st}_c$c --leg-curve measured --cmd-vel $c 0 0 \
        --heading-hold line --no-plot --distance 20 --settle-s $st --payload-kg 10 --com-shift 0.07 0 0.14 --seed 0 \
        > $O/s${st}_c$c.log 2>&1 ) &
    [ $(jobs -r | wc -l) -ge 2 ] && wait -n
  done
done
wait
$PY $H/tools/settle_sum.py $O
