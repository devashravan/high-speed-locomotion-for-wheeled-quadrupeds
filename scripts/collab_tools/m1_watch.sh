#!/usr/bin/env bash
# After the Plan M trial: student-only evaluator screen of the first and the last saved checkpoint against b1d_1076
# (the unloaded reference) and teammate B at 3 m/s (the loaded reference). 45 cases per policy, seeds 0-2 (flat unloaded 0-5),
# obs noise, 0 ms, 100 m, command = the package maximum (7.0 ours, 3.0 teammate B) unless named:
#   unloaded: flat (6, peak + posture), flat at command 4.0 (3), bars 10 cm (3), uneven 6 cm (3)
#   10 kg centred c0 / front-centre x+7 / front-left cFL  x  flat / bars / uneven (27);  c0 on bars at command 4.0 (3)
# Usage: m1_watch.sh <run>   Out: speed/m1_<run>.txt
set -u
RN=${1:-m1a}
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/m1_$RN.txt; : > $OUT
fail() { echo "M1_WATCH_FAIL $*" >> $OUT; exit 1; }
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1); [ -n "$R" ] || fail "no run dir"
O=$H/speed/m1/$(basename "$R"); mkdir -p $O
BASE=$C/pkg_b1d_1076_c70
[ -f $BASE/model_jit.pt ] && [ -f $C/pkg_arpit_c3/model_jit.pt ] || fail "missing a reference package"
CASES=()
run() {
  local L="$1" J="$2" n="$3"; shift 3
  mkdir -p $O/$L; CASES+=("$O/$L/$n")
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  rm -rf "$O/$L/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot --obs-noise 1 --distance 100 --duration 90 "$@" > "$O/$L/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge ${XT_JOBS:-16} ]; do wait -n; done
}
pay() { case $1 in none) echo "";; c0) echo "--payload-kg 10 --com-shift 0 0 0.14";; x+7) echo "--payload-kg 10 --com-shift 0.07 0 0.14";;
        cFL) echo "--payload-kg 10 --com-shift 0.07 0.07 0.14";; esac; }
ter() { case $1 in flat) echo "";; bars) echo "--terrain bars --terrain-height 0.10";; uneven) echo "--terrain uneven --terrain-height 0.06";; esac; }
screen() {  # <label> <jit>
  local L=$1 J=$2 s t p
  for s in 0 1 2 3 4 5; do run $L $J "F__none__flat__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0; done
  for s in 0 1 2; do
    run $L $J "F__none__flat4__s$s" --seed $s --noise-seed $s --cmd-vel 4.0 0 0
    run $L $J "N__none__bars__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 $(ter bars)
    run $L $J "N__none__uneven__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 $(ter uneven)
    # Codex 139: loaded runs at a matched 3.0 command too (teammate B-c3's "max" is 3.0, ours 7.0)
    for p in c0 x+7 cFL; do run $L $J "P__${p}__bars3__s$s" --seed $s --noise-seed $s --cmd-vel 3.0 0 0 $(ter bars) $(pay $p); done
    for t in flat bars uneven; do for p in c0 x+7 cFL; do
      run $L $J "P__${p}__${t}__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 $(ter $t) $(pay $p)
    done; done
  done
}
screen ref_1076 $BASE/model_jit.pt
screen ref_arpit_c3 $C/pkg_arpit_c3/model_jit.pt
ALL=$(ls $R/model_*.pt | grep -v _jit | sort -V | sed -n "s/^.*model_\([0-9]*\)\.pt$/\1/p" | grep -vx 1076)
# Codex 139: exactly the checkpoints after 5 and after 15 updates (resume at 1076: updates 1076..1090), no substitutes
PICK=${XT_M_PICK:-"1080 1090"}
for M in $PICK; do [ -f $R/model_$M.pt ] || fail "checkpoint $M not saved (saved: $(echo $ALL))"; done
n=0
for M in $PICK; do
  J=$R/model_${M}_jit.pt; [ -f "$J" ] || fail "missing $J"
  L=${RN}_$M; P=$C/pkg_$(basename "$R")_${M}_c70; mkdir -p $P; cp $J $P/model_jit.pt || fail "copy"; rm -rf $P/params; cp -r $BASE/params $P/ || fail "params"
  screen $L $P/model_jit.pt; n=$((n+1))
done
wait
[ $n -gt 0 ] || fail "no checkpoints"
miss=0
for c in "${CASES[@]}"; do { [ -f "$c/metrics.json" ] && [ -f "$c/timeseries.npz" ]; } || { echo "missing $c" >> $OUT; miss=$((miss+1)); }; done
echo "checkpoints screened: $(echo $PICK) of saved $(echo $ALL); cases ${#CASES[@]} (51 per policy), missing $miss" >> $OUT
[ $miss -eq 0 ] || fail "incomplete screen"
echo "######## unloaded flat peak per seed (stop rule: student below 1076 on the same seed)" >> $OUT
$PY -W ignore tools/m1_peak.py $O >> $OUT 2>&1 || fail "peak"
echo "######## results" >> $OUT
$PY -W ignore tools/ow_sum.py $O >> $OUT 2>&1 || fail "summary"
echo "######## posture" >> $OUT
$PY -W ignore tools/posture_audit.py $O >> $OUT 2>&1 || fail "posture"
echo "######## posture per seed, unloaded (tolerances vs ref_1076 on the same seed: wheels 5 mm, dip 0.5 deg, tracks 10 mm, hips 1 deg, gap not smaller)" >> $OUT
XT_PA_PER_SEED=1 XT_PA_CASE=F__none,N__none $PY -W ignore tools/posture_audit.py $O ref_1076 ${RN}_ >> $OUT 2>&1 || fail "posture per seed"
find $O -name "*.log" -size -200k -delete
echo "M1_WATCH_DONE $(date +%H:%M)" >> $OUT
