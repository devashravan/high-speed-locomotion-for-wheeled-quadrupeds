#!/usr/bin/env bash
# Record comparison videos for one DHAV-1W policy, grouped by the six points of the
# model comparison (23 Nov: Deva model_2999 vs Roll model_1999), so two policies can
# be watched side by side case by case. Every speed comes from the policy's own
# deploy.yaml (its top speed), heading hold off, all runs in spec.
#
#   p1 body height     stand_still (10 s), dash_flat
#   p2 10 kg payload   m10_x+7, m10_y+7, m10_y-7, m10_corner (100 m dashes at max vx)
#   p3 leg use         roll_2ms (straight at min(2, max vx) m/s, 12 s), turn_envelope_half
#                      (half speed + the safe turn rate)
#   p4 placement       spin_left (max wz on the spot), turn_envelope_max (max vx + safe wz),
#                      calf / track width / wheels under the hips
#   p5 heading drift   uneven5cm_s0 / _s1 (100 m, no heading hold), dash_flat (p1)
#   p6 stepping        bars_10cm, step_10cm, blocks_10cm, stack_flat (10 kg corner + 3 x 250 N
#                      + random mu + 20 ms + noise)
#
#   scripts/record_compare_dhav1w.sh <label> <policy_jit.pt> [--jobs N] [--out DIR] [--dry-run]
#
# Output: <out>/<label>/<point>_<case>/{video.mp4, timeseries.png, metrics.json} and
# <out>/<label>/index.md (one row per video with height, tilt, fall, drift, calf margin,
# foot force, track width proxies). Default out: videos/compare. Env: PY, LAT_ACC (2.5).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
LABEL="$1"; CKPT="$2"; shift 2
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }
CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"
JOBS="$(nproc 2>/dev/null || echo 4)"; OUT="videos/compare"; DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;; --out) OUT="$2"; shift 2 ;; --dry-run) DRY=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
PY="${PY:-python}"; LAT_ACC="${LAT_ACC:-2.5}"
DIR="$OUT/$LABEL"

read -r VX WZ VHALF WHALF WMAX VROLL < <("$PY" - "$CKPT" "$LAT_ACC" <<'PYEOF'
import sys
from pathlib import Path
import yaml
ckpt, lat = Path(sys.argv[1]), float(sys.argv[2])
path = next((p for p in (ckpt.parent / "deploy.yaml", ckpt.parent / "params" / "deploy.yaml") if p.exists()), None)
if path is None:
    sys.exit(f"[compare] no deploy.yaml next to {ckpt}")
lim = yaml.unsafe_load(open(path))["twist_command"]
vx, wz = max(lim["lin_vel_x"]), max(lim["ang_vel_z"])
env = lambda v: min(wz, lat / v) if v > 0 else wz
f = lambda x: f"{x:.3g}"
print(f(vx), f(wz), f(vx / 2), f(env(vx / 2)), f(env(vx)), f(min(2.0, vx)))
PYEOF
)
[[ -n "${VX:-}" ]] || exit 2

DASH=(--cmd-vel max 0 0 --distance 100 --heading-hold off)
STACK=(--payload-kg 10 --com-shift 0.07 0.07 0.14 --push-force 250 --push-dur 0.1 --push-count 3
       --push-side alternate --friction-random 0.3 1.0 5 --latency-ms 20 --obs-noise 1 --encoder-bias 0.015)
CASES=()
c() { local name="$1" seed="$2"; shift 2; CASES+=("$name"$'\t'"$seed"$'\t'"$(printf '%q ' "$@")"); }
c p1_stand_still 0 --cmd-vel 0 0 0 --duration 10
c p1_dash_flat 0 "${DASH[@]}"
c p2_m10_x+7 0 "${DASH[@]}" --payload-kg 10 --com-shift 0.07 0 0
c p2_m10_y+7 0 "${DASH[@]}" --payload-kg 10 --com-shift 0 0.07 0
c p2_m10_y-7 0 "${DASH[@]}" --payload-kg 10 --com-shift 0 -0.07 0
c p2_m10_corner 0 "${DASH[@]}" --payload-kg 10 --com-shift 0.07 0.07 0.14
c p3_roll_2ms 0 --cmd-vel "$VROLL" 0 0 --duration 12
c p3_turn_envelope_half 0 --cmd-schedule "0:$VHALF,0,0" "3:$VHALF,0,$WHALF" --duration 9
c p4_spin_left 0 --cmd-vel 0 0 max --duration 10
c p4_turn_envelope_max 0 --cmd-schedule "0:$VX,0,0" "3:$VX,0,$WMAX" --duration 9
c p5_uneven5cm_s0 0 "${DASH[@]}" --terrain uneven --terrain-height 0.05
c p5_uneven5cm_s1 1 "${DASH[@]}" --terrain uneven --terrain-height 0.05
c p6_bars_10cm 0 "${DASH[@]}" --terrain bars --terrain-height 0.10
c p6_step_10cm 0 "${DASH[@]}" --terrain step --terrain-height 0.10
c p6_blocks_10cm 0 "${DASH[@]}" --terrain blocks --terrain-height 0.10
c p6_stack_flat 0 "${DASH[@]}" "${STACK[@]}"

echo "[compare] $LABEL : $CKPT"
echo "[compare] limits: max vx $VX, max wz $WZ; half speed $VHALF with wz $WHALF; max vx with safe wz $WMAX; roll $VROLL"
echo "[compare] out   : $DIR  (${#CASES[@]} videos, all in spec)"
if [[ "$DRY" == 1 ]]; then
  for x in "${CASES[@]}"; do IFS=$'\t' read -r n s a <<< "$x"; printf '  %-24s seed %s  %s\n' "$n" "$s" "$a"; done; exit 0
fi
mkdir -p "$DIR"; echo "$CKPT" > "$DIR/policy.txt"

run_one() {
  local n="$1" s="$2" a="$3"; local -a args; eval "args=($a)"; local o="$DIR/$n"; mkdir -p "$o"
  if MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1 "$PY" scripts/eval_scenario_dhav1w.py --policy "$CKPT" \
       --name "$n" --seed "$s" --out "$o" --video "${args[@]}" > "$o/run.log" 2>&1; then
    echo "[compare] ok    $n"
  else
    echo "[compare] ERROR $n (see $o/run.log; try MUJOCO_GL=osmesa)"
  fi
}
for x in "${CASES[@]}"; do
  IFS=$'\t' read -r n s a <<< "$x"
  [[ -f "$DIR/$n/video.mp4" ]] && continue
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
  run_one "$n" "$s" "$a" &
done
wait || true

"$PY" - "$DIR" <<'PYEOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
point = {"p1": "1 body height", "p2": "2 payload 10 kg", "p3": "3 leg use", "p4": "4 placement",
         "p5": "5 heading drift", "p6": "6 stepping / stacked"}
def f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))
L = [f"# Comparison videos: {d.name}", "", f"Policy `{(d / 'policy.txt').read_text().strip()}`", "",
     "| point | video | status | time s | speed mean | height mean | tilt peak | off line m | heading err deg | calf margin | foot force bw | min clearance m |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for run in sorted(p for p in d.iterdir() if p.is_dir()):
    mp = run / "metrics.json"
    if not mp.exists():
        L.append(f"| {point.get(run.name[:2], '?')} | {run.name} | ERROR | | | | | | | | | |"); continue
    m = json.loads(mp.read_text())["metrics"]
    st = "FELL (" + str(m.get("fall_cause")) + ")" if m.get("fell") else ("ok" if m.get("completed") else str(m.get("end_reason")))
    if m.get("self_collision"):
        st += ", self collision"
    vid = f"[{run.name}]({run.name}/video.mp4)" if (run / "video.mp4").exists() else run.name
    L.append(f"| {point.get(run.name[:2], '?')} | {vid} | {st} | {f(m.get('dash_time_s'))} | {f(m.get('speed_mean'))} | "
             f"{f(m.get('height_mean'), 3)} | {f(m.get('tilt_peak_deg'), 1)} | {f(m.get('lateral_final_m'))} | "
             f"{f(m.get('heading_err_peak_deg'), 1)} | {f(m.get('calf_margin_min_rad'), 3)} | {f(m.get('grf_foot_peak_bw'))} | "
             f"{f(m.get('min_clearance_m'), 3)} |")
L += ["", "What to watch per point: 1 trunk never above the default stance; 2 no lean or drift with the shifted payload;",
      "3 legs quiet while rolling (no stomping); 4 wheels under the hips, hips near 0, no tuck in the spin, calf off its stop;",
      "5 holds the line with no driver; 6 steps or lifts over the obstacle instead of nosediving; survives the stack."]
(d / "index.md").write_text("\n".join(L) + "\n")
print("\n".join(L[:6 + len(list(d.iterdir()))]))
print(f"[compare] wrote {d / 'index.md'}")
PYEOF
