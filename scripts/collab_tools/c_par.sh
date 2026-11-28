#!/usr/bin/env bash
# Parent check for Objective C: c_diag's P part (10 kg at the 9 PS COM cases, uneven / bars, s0-2) on another policy.
# Usage: c_par.sh <label> <policy_jit.pt> [jobs]   Out: ~/claude_stab/speed/cdiag_<label>/ + table.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; JOBS=${3:-18}
O=$H/speed/cdiag_$L; mkdir -p $O
run() {
  local n="$1"; shift
  [ -f "$O/$n/metrics.json" ] && [ -f "$O/$n/timeseries.npz" ] && return
  rm -rf "$O/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$n" --distance 100 --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$O/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
terr() { case $1 in uneven) echo "--terrain uneven --terrain-height 0.06";; bars) echo "--terrain bars --terrain-height 0.10";; esac; }
declare -A COM=( [c0]="0 0 0.14" [x+7]="0.07 0 0.14" [x-7]="-0.07 0 0.14" [y+7]="0 0.07 0.14" [y-7]="0 -0.07 0.14"
                 [cFL]="0.07 0.07 0.14" [cFR]="0.07 -0.07 0.14" [cRL]="-0.07 0.07 0.14" [cRR]="-0.07 -0.07 0.14" )
for tt in uneven bars; do for p in c0 x+7 x-7 y+7 y-7 cFL cFR cRL cRR; do for s in 0 1 2; do
  run "P__${p}__${tt}__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0 --payload-kg 10 --com-shift ${COM[$p]} $(terr $tt)
done; done; done
wait
$PY $H/tools/c_diag.py $O 2>&1 | sed -n '/=== P/,/=== V/p' | grep -v "^    " > $O/table.txt; echo "CPAR_DONE $L" >> $O/table.txt
cat $O/table.txt
