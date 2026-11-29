#!/usr/bin/env bash
# Mars (CPU): which ingredient of the team sweep's "stacked worst case" (group H) makes the robot fall?
# H = 100 m at the forward limit + 10 kg with the COM shifted (0.07, 0.07, 0.14) + three 250 N pushes from
# alternating sides + random friction 0.3-1.0 + 20 ms latency + observation noise and encoder bias, on flat,
# 6 cm uneven ground and 10 cm bars. Here, measured leg law, 3 seeds each:
#   full        the stack as in the sweep          base        the terrain alone
#   no_<x>      the stack without one ingredient   only_<x>    the terrain with one ingredient
# Verdict per run: ok / fell / self (self-collision) / dnf, read from metrics.json (the sweep's push-recovery
# rule is NOT applied here: this asks about staying up).
# Usage: h_ablate.sh <label> <policy_jit.pt> [jobs]     Out: ~/claude_stab/speed/hab_<label>/ , table at the end
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; JOBS=${3:-12}
O=$H/speed/hab_$L; rm -rf $O; mkdir -p $O
PAY="--payload-kg 10 --com-shift 0.07 0.07 0.14"
PUSH="--push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate"
FRIC="--friction-random 0.3 1.0 5"
LAT="--latency-ms 20"
NOISE="--obs-noise 1 --encoder-bias 0.015"
run() {  # <variant> <terrain tag> <seed> <args...>
  local v="$1" tt="$2" s="$3"; shift 3
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name h --out "$O/${v}__${tt}__s$s" --seed $s \
      --cmd-vel max 0 0 --distance 100 --heading-hold line --leg-curve measured --no-plot "$@" \
      > "$O/${v}__${tt}__s$s.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
for tt in flat uneven bars; do
  case $tt in flat) T="";; uneven) T="--terrain uneven --terrain-height 0.06";; bars) T="--terrain bars --terrain-height 0.10";; esac
  for s in 0 1 2; do
    run full $tt $s $PAY $PUSH $FRIC $LAT $NOISE $T
    run base $tt $s $T
    run no_payload $tt $s $PUSH $FRIC $LAT $NOISE $T
    run no_push $tt $s $PAY $FRIC $LAT $NOISE $T
    run no_friction $tt $s $PAY $PUSH $LAT $NOISE $T
    run no_latency $tt $s $PAY $PUSH $FRIC $NOISE $T
    run no_noise $tt $s $PAY $PUSH $FRIC $LAT $T
    run only_payload $tt $s $PAY $T
    run only_push $tt $s $PUSH $T
    run only_friction $tt $s $FRIC $T
    run only_latency $tt $s $LAT $T
    run only_noise $tt $s $NOISE $T
    run centred_payload_stack $tt $s --payload-kg 10 --com-shift 0 0 0.14 $PUSH $FRIC $LAT $NOISE $T
  done
done
wait
$PY $H/tools/h_ablate_table.py $O | tee $O/table.txt
echo "HAB_DONE $L" >> $O/table.txt
