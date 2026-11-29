#!/usr/bin/env bash
# Mars: videos of the main scenarios for the team lead (24 Nov), policy 16b @349 (official 77/93). Team-sweep case arguments,
# measured motor law, the case's own seed. Output: ~/claude_stab/speed/videos/<name>/video.mp4 + videos/summary.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; J=${1:-$H/ckpt/pkg_a16b_349_cap6/model_349_jit.pt}
O=${2:-$H/speed/videos}; ONLY=${3:-}   # ONLY=stand renders just the standing-start clip
mkdir -p $O
run() {  # $1 = name, $2 = seed, rest = case args
  local n=$1 sd=$2; shift 2
  ( cd $H/rith && PYTHONPATH=$PWD OMP_NUM_THREADS=2 MUJOCO_GL=egl PYTHONUTF8=1 $PY scripts/eval_scenario_dhav1w.py \
      --policy "$J" --name $n --out $O/$n --leg-curve measured --no-plot --video --seed $sd "$@" > $O/$n.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 3 ] && wait -n
}
# ---- standing start: 3 s at zero command, then the launch (stance before/after) ----
run 00_stand3s_launch 0      --cmd-vel max 0 0 --distance 30 --heading-hold line --settle-s 3
if [ "$ONLY" = stand ]; then wait; exit 0; fi
# ---- 10 main scenarios ----
run 01_dash_100m_flat 0      --cmd-vel max 0 0 --distance 100 --heading-hold line
run 02_dash_100m_uneven6cm 0 --cmd-vel max 0 0 --distance 100 --heading-hold line --terrain uneven --terrain-height 0.06
run 03_turn_left 0           --cmd-vel max 0 max --duration 10
run 04_stop_from_max 0       --cmd-schedule 0:max,0,0 8:0,0,0 --duration 14 --heading-hold heading
run 05_payload10kg_x+7 0     --cmd-vel max 0 0 --distance 100 --heading-hold line --payload-kg 10 --com-shift 0.07 0 0
run 06_push250N_left 0       --cmd-vel max 0 0 --distance 100 --heading-hold line --push-force 250 --push-dur 0.1 --push-side left
run 07_bars_10cm 1           --cmd-vel max 0 0 --distance 100 --heading-hold line --terrain bars --terrain-height 0.10
run 08_steps_10cm 0          --cmd-vel max 0 0 --distance 100 --heading-hold line --terrain step --terrain-height 0.10
run 09_low_friction_mu0.3 0  --cmd-vel max 0 0 --distance 100 --heading-hold line --friction 0.3
run 10_latency_10ms 0        --cmd-vel max 0 0 --distance 100 --heading-hold line --latency-ms 10
# ---- failures ----
run F1_fwdhigh10kg_pothole_deck 0 --cmd-vel 6 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 \
    --heading-hold line --payload-kg 10 --com-shift 0.07 0 0.14
run F2_brake_with_front_push 0 --cmd-schedule 0:max,0,0 8:0,0,0 --duration 14 --heading-hold heading --push-force 250 \
    --push-dur 0.1 --push-times 8.3 --push-side front
run F3_blocks_10cm_selfcollision 0 --cmd-vel max 0 0 --distance 100 --heading-hold line --terrain blocks --terrain-height 0.10
run F4_stacked_hazards_bars 2 --cmd-vel max 0 0 --distance 100 --heading-hold line --payload-kg 10 --com-shift 0.07 0.07 0.14 \
    --push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate --friction-random 0.3 1.0 5 --latency-ms 20 \
    --obs-noise 1 --encoder-bias 0.015 --terrain bars --terrain-height 0.10
run F5_stacked_hazards_uneven 1 --cmd-vel max 0 0 --distance 100 --heading-hold line --payload-kg 10 --com-shift 0.07 0.07 0.14 \
    --push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate --friction-random 0.3 1.0 5 --latency-ms 20 \
    --obs-noise 1 --encoder-bias 0.015 --terrain uneven --terrain-height 0.06
wait
$PY - $O > $O/summary.txt <<'EOF'
import glob, json, os, sys
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*"))):
    f = os.path.join(d, "metrics.json")
    if not os.path.isdir(d) or not os.path.exists(f):
        continue
    m = json.load(open(f))["metrics"]
    video = os.path.exists(os.path.join(d, "video.mp4"))
    print(f"{os.path.basename(d):32s} fell={str(m['fell']):5s} self={str(m['self_collision']):5s} "
          f"dist={m.get('distance_m', 0):6.1f} m  time={m.get('dash_time_s') or m.get('run_time_s') or 0:5.2f} s  "
          f"vx_mean={m.get('vx_mean', 0):.2f}  video={video}")
EOF
cat $O/summary.txt
