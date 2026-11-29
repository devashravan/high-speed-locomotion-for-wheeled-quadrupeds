#!/usr/bin/env bash
# Mars side (29 Nov): the team's official eval script with the default LINEAR leg law (LAW=linear, teammate D's tree, no noise
# options) for the given packages. Usage: lin.sh <label>=<package dir name> [...]   Out: speed/lin_<label>.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "disk low"; exit 1; }
for V in "$@"; do
  L=lin_${V%%=*}; J=$H/ckpt/${V#*=}/model_jit.pt
  [ -f "$J" ] || { echo "missing $J" > speed/$L.txt; continue; }
  LAW=linear bash tools/deva_sweep.sh $L $J 13 > speed/$L.log 2>&1
  { ls speed/deva_sweep | grep -a "^$L" | head -3; $PY tools/sweep93.py speed/deva_sweep $L 2>&1; tail -3 speed/$L.log; } > speed/$L.txt 2>&1
done
echo LIN_DONE >> speed/$L.txt
