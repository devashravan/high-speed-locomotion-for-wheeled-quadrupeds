#!/usr/bin/env bash
# Record the wheel-clipped A10 (the teacher to imitate) driving 12 scenarios on the measured motor:
# the data of the history-feasibility test (DISTIL_PROGRESS.md §3.3). Run from the repo root.
#
#   scripts/distil/record_all.sh [OUT_DIR]      (default analysis/distil/rec; PY=python interpreter)
#
# Needs runs/a10_200/a10_200/model_200_jit.pt. Builds, next to it, the clipped JIT (make_clip_jit.py, +-8)
# and the sweep deploy file (scripts/make_sweep_deploy.py: vx [-1, 6.0], vy +-1.2, wz +-1.5) when missing.
# Three batches of four runs in parallel. Then: python scripts/distil/fit_history.py OUT_DIR dash60,push55,stopgo 60
set -u
cd "$(git rev-parse --show-toplevel)"
OUT="${1:-analysis/distil/rec}"
PY="${PY:-python}"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONPATH=. MUJOCO_GL="${MUJOCO_GL:-glfw}"
A=runs/a10_200/a10_200
P="$A/model_200_clip8_jit.pt"; D="$A/params/deploy_vx6p0.yaml"
[ -f "$P" ] || "$PY" scripts/distil/make_clip_jit.py "$A/model_200_jit.pt" "$P" 8
[ -f "$D" ] || "$PY" scripts/make_sweep_deploy.py "$A/params/deploy.yaml" --out "$D"
mkdir -p "$OUT"
rec() { n=$1; shift
  "$PY" scripts/distil/record_policy.py "$OUT/$n.npz" -- --policy "$P" --deploy-cfg "$D" \
    --actuator-model measured --out "$OUT/out_$n" --no-plot "$@" > "$OUT/$n.log" 2>&1; echo "$n rc=$?"; }
rec dash60      --cmd-vel 6.0 0 0 --distance 100 --heading-hold line &
rec ramp        --cmd-schedule 0:2,0,0 5:4,0,0 10:5,0,0 15:5.5,0,0 20:6.3,0,0 --duration 26 --heading-hold line &
rec random      --cmd-random 1.5 4 --duration 30 --seed 3 &
rec push55      --cmd-vel 5.5 0 0 --duration 25 --push-force 250 --push-count 4 --push-side alternate --heading-hold line &
wait
rec m10         --cmd-vel 6.0 0 0 --distance 100 --payload-kg 10 --com-shift 0.07 0.07 0.14 --heading-hold line &
rec uneven      --cmd-vel 5.0 0 0 --distance 100 --terrain uneven --terrain-height 0.06 --heading-hold line &
rec lat20       --cmd-vel 6.0 0 0 --distance 100 --latency-ms 20 --heading-hold line &
rec turn        --cmd-schedule 0:5,0,0 6:5,0,0.4 12:5,0,-0.4 18:3,0,0.8 --duration 24 &
wait
rec lateral     --cmd-schedule 0:1,0.6,0 6:0,-0.8,0 12:2,0.4,0.5 --duration 18 &
rec stopgo      --cmd-schedule 0:6,0,0 8:0,0,0 11:5,0,0 18:1,0,0 --duration 24 --heading-hold line &
rec noise       --cmd-vel 6.0 0 0 --distance 100 --obs-noise 1.0 --encoder-bias 0.015 --heading-hold line &
rec fric03      --cmd-vel 5.0 0 0 --distance 100 --friction 0.3 --heading-hold line &
wait
