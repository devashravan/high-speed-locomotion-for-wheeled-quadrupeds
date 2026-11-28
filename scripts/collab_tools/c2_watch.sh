#!/usr/bin/env bash
# After the C2 distillation: screen every saved checkpoint against the unwrapped 1185 (gate-off comparator) and the
# always-on FX7 gain 0.5 wrapper on HELD-OUT seeds. Cases (0 ms, obs noise, full command, 100 m), 36 per policy:
#   bars 10 cm: 10 kg front-centre x+7 (seeds 10-18), centred c0 (10-15), unloaded (10-12), front-left cFL (10-12),
#               rear x-7 (10-12)
#   uneven 6 cm: x+7 (10-12);   flat: unloaded (10-15, peak), x+7 (10-12)
# Results live under speed/c2/<run dir name>/<label>/ so another run's files are never reused.
# Usage: c2_watch.sh <run>   Out: speed/c2_<run>.txt
set -u
RN=${1:-c2a}
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/c2_$RN.txt; : > $OUT
fail() { echo "C2_WATCH_FAIL $*" >> $OUT; exit 1; }
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1); [ -n "$R" ] || fail "no run dir"
O=$H/speed/c2/$(basename "$R"); mkdir -p $O
BASE=$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70
[ -f $C/ow_p1185_FX7g0.5/model_jit.pt ] || fail "missing the wrapped teacher package"
CASES=()
run() {
  local L="$1" J="$2" n="$3"; shift 3
  mkdir -p $O/$L; CASES+=("$O/$L/$n")
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  rm -rf "$O/$L/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot --obs-noise 1 --cmd-vel max 0 0 --distance 100 "$@" > "$O/$L/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge ${XT_JOBS:-18} ]; do wait -n; done
}
pay() { case $1 in none) echo "";; c0) echo "--payload-kg 10 --com-shift 0 0 0.14";; x+7) echo "--payload-kg 10 --com-shift 0.07 0 0.14";;
        x-7) echo "--payload-kg 10 --com-shift -0.07 0 0.14";; cFL) echo "--payload-kg 10 --com-shift 0.07 0.07 0.14";; esac; }
screen() {  # <label> <jit>
  local L=$1 J=$2 s
  for s in 10 11 12 13 14 15 16 17 18; do run $L $J "P__x+7__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay x+7); done
  for s in 10 11 12 13 14 15; do
    run $L $J "P__c0__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay c0)
    run $L $J "F__none__flat__s$s" --seed $s --noise-seed $s
  done
  for s in 10 11 12; do
    run $L $J "N__none__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10
    run $L $J "P__cFL__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay cFL)
    run $L $J "P__x-7__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay x-7)
    run $L $J "U__x+7__uneven__s$s" --seed $s --noise-seed $s --terrain uneven --terrain-height 0.06 $(pay x+7)
    run $L $J "F__x+7__flat__s$s" --seed $s --noise-seed $s $(pay x+7)
  done
}
screen ref_1185_gate_off $BASE/model_jit.pt
screen ref_FX7g0.5_always_on $C/ow_p1185_FX7g0.5/model_jit.pt
n=0
for PT in $(ls $R/model_*.pt | grep -v _jit | sort -V); do
  M=$(basename $PT | sed -n "s/^model_\([0-9]*\)\.pt$/\1/p"); [ -n "$M" ] || continue
  J=$R/model_${M}_jit.pt; [ -f "$J" ] || fail "missing $J"
  L=${RN}_$M; P=$C/pkg_$(basename "$R")_${M}_c70; mkdir -p $P; cp $J $P/model_jit.pt || fail "copy"; rm -rf $P/params; cp -r $BASE/params $P/ || fail "params"
  screen $L $P/model_jit.pt; n=$((n+1))
done
wait
[ $n -gt 0 ] || fail "no checkpoints"
miss=0
for c in "${CASES[@]}"; do { [ -f "$c/metrics.json" ] && [ -f "$c/timeseries.npz" ]; } || { echo "missing $c" >> $OUT; miss=$((miss+1)); }; done
echo "checkpoints $n, cases ${#CASES[@]} (36 per policy), missing $miss" >> $OUT
[ $miss -eq 0 ] || fail "incomplete screen"
$PY -W ignore tools/ow_sum.py $O >> $OUT 2>&1 || fail "summary"
echo "C2_WATCH_DONE $(date +%H:%M)" >> $OUT
