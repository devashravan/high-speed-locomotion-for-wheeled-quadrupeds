#!/usr/bin/env bash
# Mars side (28 Nov): OBSTACLE group (battery group E, 18 runs) of posture-wrapper variants of e6, noise seeds
# XT_SEEDS (default "0 1"), measured leg law, sensor noise on. No training. One battery at a time.
# Usage: egrp.sh <batch> <label>@<pwrap spec> [...]      Out: speed/eg_<batch>.txt   (tmux claude_eg)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/eg_$B.txt; : > $OUT
while tmux has-session -t =claude_ps 2>/dev/null || tmux has-session -t =claude_d12 2>/dev/null || pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 10; done
C=$H/ckpt; S=$C/pkg_e6_2000_c70
for V in "$@"; do
  L=eg_${V%%@*}; SPEC=${V#*@}; P=$C/pkg_$L; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/
  $PY -W ignore tools/pwrap.py $S/model_jit.pt $P/model_jit.pt "$SPEC" > /dev/null 2>> $OUT || { echo "EG_FAIL build $L" >> $OUT; exit 1; }
  for ns in ${XT_SEEDS:-0 1}; do
    [ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "EG_FAIL disk low" >> $OUT; exit 1; }
    T=${L}_nz${ns}; D=speed/deva_sweep/${T}_measured; rm -rf $D
    XARGS="--obs-noise 1 --noise-seed $ns --no-timeseries" LAW=measured bash tools/deva_sweep.sh $T $P/model_jit.pt 14 E
    $PY tools/sweep93.py speed/deva_sweep ${T}_measured >> $OUT 2>&1
    grep -i "FAIL" $D/summary.csv | cut -d, -f1-5 | sed "s/^/      /" >> $OUT
    rm -rf $D speed/deva_sweep_${T}_measured.log
  done
done
echo "EG_DONE $(date +%H:%M)" >> $OUT
