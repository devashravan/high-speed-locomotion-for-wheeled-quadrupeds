#!/usr/bin/env bash
# Runs ON the new machine (HOME = work folder). Checks the copy behaves like Mars:
#  1. evaluator: b1d_1076 flat s0 and 10 kg rear-left on bars s0, same arguments as c1_screen.sh, compared with the
#     Mars results copied along (speed/c1s_b1d_1076/...)
#  2. training: the C1 smoke (256 envs, 2 updates from 1076) on an idle GPU
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
OUT=$H/speed/verify.txt; mkdir -p speed/verify; : > $OUT
{
  echo "host $(hostname) $(date)"
  $PY --version
  J=$H/ckpt/pkg_b1d_1076_c70/model_jit.pt
  run() {
    local n="$1"; shift
    rm -rf speed/verify/$n
    ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
        $PY scripts/eval_scenario_dhav1w.py --policy $J --name c --out $H/speed/verify/$n --distance 100 --heading-hold line \
        --leg-curve measured --no-plot "$@" > $H/speed/verify/$n.log 2>&1 ) &
  }
  T0=$(date +%s)
  run F__flat__s0 --seed 0 --noise-seed 0 --obs-noise 1 --cmd-vel max 0 0
  run P__cRL__bars__s0 --seed 0 --noise-seed 0 --obs-noise 1 --cmd-vel max 0 0 --payload-kg 10 --com-shift -0.07 0.07 0.14 --terrain bars --terrain-height 0.10
  wait
  echo "evaluator wall $(( $(date +%s) - T0 )) s for 2 runs"
  $PY - <<'EOF'
import json
for n in ("F__flat__s0", "P__cRL__bars__s0"):
    try:
        a = json.load(open(f"speed/verify/{n}/metrics.json"))["metrics"]
        b = json.load(open(f"speed/c1s_b1d_1076/{n}/metrics.json"))["metrics"]
    except Exception as e:
        print(n, "MISSING", e); continue
    keys = ("vx_peak", "vx_held", "dash_time_s", "fell", "self_collision", "body_contact", "completed", "leg_sat_frac")
    print(n)
    for k in keys:
        print(f"   {k:16s} new {a.get(k)}   mars {b.get(k)}   {'SAME' if a.get(k) == b.get(k) else 'DIFF'}")
EOF
  tail -3 speed/verify/F__flat__s0.log
  echo "--- training smoke"
  bash tools/pick_gpu.sh || exit 1
  rm -f c1smoke.log
  bash tools/c1_go.sh smoke 2>&1 | grep -v "already patched"
  for i in $(seq 1 60); do tmux has-session -t =claude_c1 2>/dev/null || break; sleep 10; done
  grep -a -A25 Traceback c1smoke.log | head -40
  grep -a "^start\|exit\|Learning iteration\|Iteration time\|restored\|WARN\] terrain" c1smoke.log | tail -8
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'
  echo; echo "VERIFY_DONE $(date)"
} >> $OUT 2>&1
