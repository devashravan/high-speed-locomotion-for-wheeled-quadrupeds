#!/usr/bin/env bash
# Objective C step 1: diagnosis, no training (Codex 123 review applied). Judge's evaluator, measured leg law, 100 m,
# heading hold line, XT_EVAL_WHEEL_LOG=1 (per-wheel force / position in the timeseries).
# Unless noted: obs-noise 1 and seed s = terrain seed = noise seed (s0-2), so the 3 seeds are 3 trajectories (the
# 27 Nov H ablation's payload-only bars runs had no noise or delay: their 3 "seeds" were one trajectory).
#   R  bars run-up shift, noise-free: none / c0 / cFL payload x runup 2.0-4.0 (fall tied to a bar index or distance?)
#   P  payload map: 10 kg at the 9 PS whole-robot COM cases (deploy_payload.FULL_EXTENT_CASES, all z +0.14)
#      x uneven 6 cm / bars 10 cm x s0-2, full command (flat deferred to the gate: C 7/7 there already)
#   V  speed bracket: cFL, commands 3 / 4 / 5 (max = P's cFL runs) x uneven / bars x s0-2
#   L  rough delay, unloaded: 0 / 10 / 20 ms at max x uneven / bars x s0-2
#   LP payload + delay: 20 ms with c0 and cFL at max x uneven / bars x s0-2
#   U  uneven layouts s0-2 replayed noise-free at 0 ms: none / c0 / cFL (first destabilising bump across loads)
# Usage: c_diag.sh <label> <policy_jit.pt> [jobs]   Out: ~/claude_stab/speed/cdiag_<label>/ + table.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; JOBS=${3:-18}
O=$H/speed/cdiag_$L; mkdir -p $O
NOISE="--obs-noise 1"
run() {  # <run name> <args...>   (resumable: skips a run whose metrics.json AND timeseries.npz exist)
  local n="$1"; shift
  [ -f "$O/$n/metrics.json" ] && [ -f "$O/$n/timeseries.npz" ] && return
  rm -rf "$O/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$n" --distance 100 --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$O/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
terr() { case $1 in flat) echo "";; uneven) echo "--terrain uneven --terrain-height 0.06";;
                    bars) echo "--terrain bars --terrain-height 0.10";; esac; }
declare -A COM=( [c0]="0 0 0.14" [x+7]="0.07 0 0.14" [x-7]="-0.07 0 0.14" [y+7]="0 0.07 0.14" [y-7]="0 -0.07 0.14"
                 [cFL]="0.07 0.07 0.14" [cFR]="0.07 -0.07 0.14" [cRL]="-0.07 0.07 0.14" [cRR]="-0.07 -0.07 0.14" )
pay() { case $1 in nopay) echo "";; *) echo "--payload-kg 10 --com-shift ${COM[$1]}";; esac; }
# R first (noise-free, bars have no randomness: one run per cell is the whole answer)
for p in nopay c0 cFL; do for ru in 2.0 2.5 3.0 3.5 4.0; do
  run "R__${p}__ru${ru}__s0" --seed 0 --cmd-vel max 0 0 $(pay $p) --runup $ru $(terr bars)
done; done
for s in 0 1 2; do for p in nopay c0 cFL; do run "U__${p}__uneven__s$s" --seed $s --cmd-vel max 0 0 $(pay $p) $(terr uneven); done; done
for tt in uneven bars; do for p in c0 x+7 x-7 y+7 y-7 cFL cFR cRL cRR; do for s in 0 1 2; do
  run "P__${p}__${tt}__s$s" --seed $s --noise-seed $s $NOISE --cmd-vel max 0 0 $(pay $p) $(terr $tt)
done; done; done
for tt in uneven bars; do for s in 0 1 2; do
  for lat in 0 10 20; do run "L__l${lat}__${tt}__s$s" --seed $s --noise-seed $s $NOISE --cmd-vel max 0 0 --latency-ms $lat $(terr $tt); done
  for p in c0 cFL; do run "LP__${p}__${tt}__s$s" --seed $s --noise-seed $s $NOISE --cmd-vel max 0 0 --latency-ms 20 $(pay $p) $(terr $tt); done
  for c in 3.0 4.0 5.0; do run "V__c${c}__${tt}__s$s" --seed $s --noise-seed $s $NOISE --cmd-vel $c 0 0 $(pay cFL) $(terr $tt); done
done; done
wait
$PY $H/tools/c_diag.py $O > $O/table.txt 2>&1; echo "c_diag.py exit $?" >> $O/table.txt
echo "CDIAG_DONE $L" >> $O/table.txt
cat $O/table.txt
