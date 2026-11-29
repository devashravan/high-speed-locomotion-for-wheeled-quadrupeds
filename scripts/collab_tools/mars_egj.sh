#!/usr/bin/env bash
# Mars side (28 Nov): OBSTACLE group (battery group E, 18 runs) of trained packages, noise seeds XT_SEEDS (default
# "0 1 2 3 4 5"), measured leg law, sensor noise on. One battery at a time.
# Usage: egj.sh <batch> <label>=<package dir name> [...]      Out: speed/egj_<batch>.txt   (tmux claude_eg)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/egj_$B.txt; : > $OUT
while tmux has-session -t =claude_ps 2>/dev/null || tmux has-session -t =claude_d12 2>/dev/null || pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 10; done
for V in "$@"; do
  L=egj_${V%%=*}; J=$H/ckpt/${V#*=}/model_jit.pt; [ -f "$J" ] || { echo "EGJ_FAIL missing $J" >> $OUT; exit 1; }
  for ns in ${XT_SEEDS:-0 1 2 3 4 5}; do
    [ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "EGJ_FAIL disk low" >> $OUT; exit 1; }
    T=${L}_nz${ns}; D=speed/deva_sweep/${T}_measured; rm -rf $D
    XARGS="--obs-noise 1 --noise-seed $ns --no-timeseries" LAW=measured bash tools/deva_sweep.sh $T $J 14 ${XT_GROUP:-E}
    $PY tools/sweep93.py speed/deva_sweep ${T}_measured >> $OUT 2>&1
    grep -i "FAIL" $D/summary.csv | cut -d, -f1-5 | sed "s/^/      /" >> $OUT
    rm -rf $D speed/deva_sweep_${T}_measured.log
  done
done
echo "EGJ_DONE $(date +%H:%M)" >> $OUT
