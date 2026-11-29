#!/usr/bin/env bash
# Record evaluator videos (teammate A's eval_scenario_dhav1w.py --video) of one exported policy.
# Usage: record_videos.sh <policy_jit.pt> <work_dir> <video_dir>
# work_dir gets one folder per test (metrics.json, timeseries.npz, video.mp4, log);
# video_dir gets the numbered mp4 copies.
set -u
P="$1"; W="$2"; V="$3"; mkdir -p "$W" "$V"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cd "/d/inter iit/rith-run-readonly"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COMMON=(--seed 0 --heading-hold off --no-plot --video)
run() {  # run <name> <args...>
  local N="$1"; shift
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$N" --out "$W/$N" "${COMMON[@]}" "$@" > "$W/$N.log" 2>&1
  [ -f "$W/$N/video.mp4" ] && cp "$W/$N/video.mp4" "$V/$N.mp4"
}
run 01_100m_official_law  --cmd-vel 6.0 0 0 --distance 100 --leg-curve linear &
run 02_100m_measured_law  --cmd-vel 6.0 0 0 --distance 100 --leg-curve measured &
run 03_uneven_10cm_finish --cmd-vel 6.0 0 0 --distance 100 --runup 90 --terrain uneven --terrain-height 0.10 --leg-curve linear &
wait
run 04_two_250N_shoves    --cmd-vel 6.0 0 0 --duration 14 --push-force 250 --push-dur 0.1 --push-times 4 9 --push-side alternate --leg-curve linear &
run 05_payload_10kg_com   --cmd-vel 3.6 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --payload-kg 10 --com-shift 0.07 0 0 --leg-curve linear &
run 06_blocks_10cm        --cmd-vel 6.0 0 0 --distance 60 --runup 40 --terrain blocks --terrain-height 0.10 --leg-curve linear &
wait
"$PY" - "$W" <<'PYEOF'
import json, os, sys
W = sys.argv[1]
for n in sorted(d for d in os.listdir(W) if os.path.isdir(os.path.join(W, d))):
    f = os.path.join(W, n, "metrics.json")
    if not os.path.isfile(f):
        print(f"{n:24s} NO RESULT"); continue
    J = json.load(open(f)); m = J["metrics"]; p = J.get("pushes", [])
    print(f"{n:24s} end {m['end_reason']:8s} fell {m['fell']}  t {m.get('run_time_s', 0):6.2f} s  dist {m.get('distance_m', 0):6.1f} m  "
          f"vx held {m.get('vx_held', 0):5.2f} peak {m.get('vx_peak', 0):5.2f}  lateral {m.get('lateral_final_m', 0):+6.2f} m  "
          f"self {m.get('self_collision')} body {m.get('body_contact')}"
          + (f"  pushes {[(round(x.get('recover_s') or -1, 2)) for x in p]}" if p else ""))
PYEOF
