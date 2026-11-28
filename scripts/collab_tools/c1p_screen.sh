#!/usr/bin/env bash
# Probe P1 screen: bars 10 cm, full command, obs noise, 0 ms; 10 kg at c0 / cFL x seeds 0-8 (s0-2 = the matched
# step 1 / C1 cases, s3-8 fresh) + unloaded s0-2 (21 runs). Exits 1 unless all have metrics + timeseries.
# Usage: c1p_screen.sh <label> <policy_jit.pt> [jobs]   Out: ~/claude_stab/speed/c1p_<label>/
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
L="$1"; JOBS=${3:-18}
O=$H/speed/c1p_$L; mkdir -p $O || exit 1
rm -f $O/done.txt || exit 1
J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
[ -f "$J" ] || { echo "c1p_screen: missing policy $J"; exit 1; }
CASES=()
run() {
  local n="$1"; shift
  CASES+=("$n")
  [ -f "$O/$n/metrics.json" ] && [ -f "$O/$n/timeseries.npz" ] && return
  rm -rf "$O/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$n" --distance 100 --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$O/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
B="--terrain bars --terrain-height 0.10 --obs-noise 1 --cmd-vel max 0 0"
for s in 0 1 2 3 4 5 6 7 8; do
  run "P__c0__bars__s$s" --seed $s --noise-seed $s $B --payload-kg 10 --com-shift 0 0 0.14
  run "P__cFL__bars__s$s" --seed $s --noise-seed $s $B --payload-kg 10 --com-shift 0.07 0.07 0.14
done
for s in 0 1 2; do run "N__none__bars__s$s" --seed $s --noise-seed $s $B; done
wait
miss=0
for n in "${CASES[@]}"; do
  { [ -f "$O/$n/metrics.json" ] && [ -f "$O/$n/timeseries.npz" ]; } || { echo "c1p_screen: missing $n"; miss=$((miss+1)); }
done
[ ${#CASES[@]} -eq 21 ] && [ $miss -eq 0 ] || { echo "c1p_screen: $L incomplete"; exit 1; }
echo "C1P_DONE $L" > $O/done.txt
