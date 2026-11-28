#!/usr/bin/env bash
# C1 checkpoint screen (same cases as the C step 1 diagnosis, so 1076 is the matched parent):
#   P  10 kg at the 9 PS COM cases x uneven 6 cm / bars 10 cm x s0-2, full command, obs noise   (54)
#   L  unloaded 0 / 10 / 20 ms x uneven / bars x s0-2                                         (18)
#   LP 20 ms + c0 / cFL x uneven / bars x s0-2                                                (12)
#   F  flat, unloaded, 0 ms, noise seeds 0-5 (peak + flat wheel gap)                           (6)
# Resumable (a case with metrics.json + timeseries.npz is kept). Exits 1 unless all 90 cases have both files; done.txt
# is written only then. Usage: c1_screen.sh <label> <policy_jit.pt> [jobs]   Out: ~/claude_stab/speed/c1s_<label>/
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
L="$1"; JOBS=${3:-18}
O=$H/speed/c1s_$L; mkdir -p $O || exit 1
rm -f $O/done.txt || { echo "c1_screen: cannot clear $O/done.txt"; exit 1; }
J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
[ -f "$J" ] || { echo "c1_screen: missing policy $J"; exit 1; }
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
terr() { case $1 in uneven) echo "--terrain uneven --terrain-height 0.06";; bars) echo "--terrain bars --terrain-height 0.10";; esac; }
declare -A COM=( [c0]="0 0 0.14" [x+7]="0.07 0 0.14" [x-7]="-0.07 0 0.14" [y+7]="0 0.07 0.14" [y-7]="0 -0.07 0.14"
                 [cFL]="0.07 0.07 0.14" [cFR]="0.07 -0.07 0.14" [cRL]="-0.07 0.07 0.14" [cRR]="-0.07 -0.07 0.14" )
for s in 0 1 2 3 4 5; do run "F__flat__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0; done
for tt in uneven bars; do for s in 0 1 2; do
  for p in c0 x+7 x-7 y+7 y-7 cFL cFR cRL cRR; do
    run "P__${p}__${tt}__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0 --payload-kg 10 --com-shift ${COM[$p]} $(terr $tt)
  done
  for lat in 0 10 20; do run "L__l${lat}__${tt}__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0 --latency-ms $lat $(terr $tt); done
  for p in c0 cFL; do
    run "LP__${p}__${tt}__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0 --latency-ms 20 --payload-kg 10 --com-shift ${COM[$p]} $(terr $tt)
  done
done; done
wait
miss=0
for n in "${CASES[@]}"; do
  { [ -f "$O/$n/metrics.json" ] && [ -f "$O/$n/timeseries.npz" ]; } || { echo "c1_screen: missing output $n"; miss=$((miss+1)); }
done
[ ${#CASES[@]} -eq 90 ] && [ $miss -eq 0 ] || { echo "c1_screen: $L incomplete (${#CASES[@]} cases, $miss missing)"; exit 1; }
echo "C1S_DONE $L" > $O/done.txt
