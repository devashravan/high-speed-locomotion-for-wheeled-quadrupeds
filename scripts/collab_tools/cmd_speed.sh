#!/usr/bin/env bash
# Mars (CPU): does a HIGHER command give the speed back? Standing 100 m on the measured leg law, seed 0, at
# forward commands 6.0 / 6.5 / 7.0 (given as numbers, so the deploy.yaml limit does not matter).
# Usage: cmd_speed.sh <label> <policy_jit.pt> [<label> <policy_jit.pt> ...]
# Out: ~/claude_stab/speed/cs_<label>_<cmd>/ ; one clearance_table line per run.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; S=$H/speed
while [ $# -ge 2 ]; do
  L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2
  for c in 6.0 6.5 7.0; do
    out=$S/cs_${L}_${c/./}; rm -rf $out $out.log
    ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
        scripts/eval_scenario_dhav1w.py --policy "$J" --name d --out "$out" --cmd-vel $c 0 0 --distance 100 --seed 0 \
        --heading-hold off --leg-curve measured --no-plot > "$out.log" 2>&1 ) &
  done
  wait
  $PY $H/tools/clearance_table.py $S/cs_${L}_60 $S/cs_${L}_65 $S/cs_${L}_70
done
