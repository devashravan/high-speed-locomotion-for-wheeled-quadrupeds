#!/usr/bin/env bash
# Plan M step 1 (Mars, NO training, 16 evaluator jobs). Out: speed/m2/<label>/<case>__s<seed>/, speed/m2_checks.txt
#  A1 teammate B@3 (pkg_arpit_c3) on fresh seeds 10-12: 10 kg at the 9 PS COMs on bars 10 cm and uneven 6 cm; and on FLAT s0-2
#  A2 teammate B@3 front corners + 10 / 20 ms delay on bars and uneven, s0-2;  A2b loaded pushes (10 kg c0 and cFL, 250 N)
#  A3 the team battery groups C and H for teammate B@3 (measured law, deva_sweep.sh)
#  E  light payloads 2 / 4 / 6 / 8 kg at c0, x+7, cFL on bars: b1d_1076 at max and teammate B@3, s0-2
#  D  recordings of the policy inputs (rec_eval.py): b1d_1076 flat / bars / uneven x none / c0 / x+7 / x-7 / cFL, s0-2;
#     teammate B@3 a few loaded runs (rebuild parity)  -> speed/m2rec, analysed by m2_probe.py
#  F  posture audit (upgraded, per case, worst seed) for teammate B@3 and 1076
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/m2; R=$H/speed/m2rec; OUT=$H/speed/m2_checks.txt; : > $OUT
A=$C/pkg_arpit_c3/model_jit.pt; B=$C/pkg_b1d_1076_c70/model_jit.pt
[ -f $A ] && [ -f $B ] || { echo "missing packages" >> $OUT; exit 1; }
declare -A POL=( [arpit_c3]=$A [b1d_1076]=$B )
declare -A COM=( [c0]="0 0 0.14" [x+7]="0.07 0 0.14" [x-7]="-0.07 0 0.14" [y+7]="0 0.07 0.14" [y-7]="0 -0.07 0.14"
                 [cFL]="0.07 0.07 0.14" [cFR]="0.07 -0.07 0.14" [cRL]="-0.07 0.07 0.14" [cRR]="-0.07 -0.07 0.14" )
run() {  # <root> <script: eval|rec> <label> <case> <args...>
  local root="$1" kind="$2" L="$3" n="$4"; shift 4
  mkdir -p $root/$L
  [ -f "$root/$L/$n/metrics.json" ] && [ -f "$root/$L/$n/timeseries.npz" ] && return
  rm -rf "$root/$L/$n"
  local scr=scripts/eval_scenario_dhav1w.py; [ $kind = rec ] && scr=$H/tools/rec_eval.py
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY $scr --policy ${POL[$L]} --name c --out "$root/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot --obs-noise 1 --cmd-vel max 0 0 "$@" > /dev/null 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 16 ]; do wait -n; done
}
BARS="--terrain bars --terrain-height 0.10"; UNE="--terrain uneven --terrain-height 0.06"
# A1
for p in c0 x+7 x-7 y+7 y-7 cFL cFR cRL cRR; do
  for s in 10 11 12; do
    run $O eval arpit_c3 "A1bars__${p}__s$s" --seed $s --noise-seed $s --distance 100 $BARS --payload-kg 10 --com-shift ${COM[$p]}
    run $O eval arpit_c3 "A1uneven__${p}__s$s" --seed $s --noise-seed $s --distance 100 $UNE --payload-kg 10 --com-shift ${COM[$p]}
  done
  for s in 0 1 2; do run $O eval arpit_c3 "A1flat__${p}__s$s" --seed $s --noise-seed $s --distance 100 --payload-kg 10 --com-shift ${COM[$p]}; done
done
# A2
for p in cFL cFR; do for lat in 10 20; do for s in 0 1 2; do
  run $O eval arpit_c3 "A2bars_l${lat}__${p}__s$s" --seed $s --noise-seed $s --distance 100 $BARS --latency-ms $lat --payload-kg 10 --com-shift ${COM[$p]}
  run $O eval arpit_c3 "A2uneven_l${lat}__${p}__s$s" --seed $s --noise-seed $s --distance 100 $UNE --latency-ms $lat --payload-kg 10 --com-shift ${COM[$p]}
done; done; done
for p in c0 cFL; do for s in 0 1 2; do
  run $O eval arpit_c3 "A2push3_flat__${p}__s$s" --seed $s --noise-seed $s --distance 100 --payload-kg 10 --com-shift ${COM[$p]} --push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate
  run $O eval arpit_c3 "A2push3_bars__${p}__s$s" --seed $s --noise-seed $s --distance 100 $BARS --payload-kg 10 --com-shift ${COM[$p]} --push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate
done; done
# E
for kg in 2 4 6 8; do for p in c0 x+7 cFL; do for s in 0 1 2; do
  for L in b1d_1076 arpit_c3; do
    run $O eval $L "Ebars_m${kg}__${p}__s$s" --seed $s --noise-seed $s --distance 100 $BARS --payload-kg $kg --com-shift ${COM[$p]}
  done
done; done; done
# D recordings
for s in 0 1 2; do
  for g in flat bars uneven; do
    case $g in flat) T="";; bars) T="$BARS";; uneven) T="$UNE";; esac
    run $R rec b1d_1076 "${g}__none__s$s" --seed $s --noise-seed $s --distance 60 $T
    for p in c0 x+7 x-7 cFL; do
      run $R rec b1d_1076 "${g}__${p}__s$s" --seed $s --noise-seed $s --distance 60 $T --payload-kg 10 --com-shift ${COM[$p]}
    done
  done
done
for p in c0 cFL; do run $R rec arpit_c3 "bars__${p}__s0" --seed 0 --noise-seed 0 --distance 60 $BARS --payload-kg 10 --com-shift ${COM[$p]}; done
run $R rec arpit_c3 "flat__none__s0" --seed 0 --noise-seed 0 --distance 40
wait
echo "######## A1 / A2 / E results (ow_sum)" >> $OUT
$PY -W ignore tools/ow_sum.py $O 2>&1 | cut -c1-118 >> $OUT
echo "######## F posture (teammate B@3 and 1076 in the E sweep)" >> $OUT
$PY -W ignore tools/posture_audit.py $O >> $OUT 2>&1
echo "######## c / d / e probes" >> $OUT
$PY -W ignore tools/m2_probe.py $R >> $OUT 2>&1
find $O -name timeseries.npz -path "*A1*" -delete; find $R -name timeseries.npz -delete
# A3 battery groups C and H for teammate B@3
echo "######## A3 battery C, H (teammate B@3, measured law)" >> $OUT
rm -rf speed/deva_sweep/arpit_c3_measured
LAW=measured bash tools/deva_sweep.sh arpit_c3 $A 16 C,H
$PY tools/sweep93.py speed/deva_sweep arpit_c3_measured >> $OUT 2>&1
grep -h "FAIL\|MISSING" speed/deva_sweep/arpit_c3_measured/summary.md 2>/dev/null | head -20 >> $OUT
echo M2_DONE >> $OUT
