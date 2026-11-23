#!/usr/bin/env bash
# Sweep one DHAV-1W policy over the scenario set built from the xTerra problem
# statement, then write a pass / fail summary.
#
#   scripts/eval_scenario_dhav1w.sh <checkpoint.pt> [options] [-- extra eval_scenario args]
#
#   --groups A,C,D   only these groups (default: all, A-H)
#   --seeds N        seeds for the cases that have randomness in them (default 3)
#   --jobs N         runs in parallel (default: number of cores)
#   --out DIR        sweep folder (default analysis/scenario_sweep_dhav1w/<run>/<checkpoint>)
#   --dry-run        list the runs and their count, run nothing
#
# Every speed comes from the checkpoint's deploy.yaml twist_command limits, so a
# policy is tested at the top speed it claims (and that the evaluator reads).
# Track runs are 100 m from standing with NO heading hold: the judge (16 Nov)
# confirmed the hidden sim eval has no heading control, so the policy must keep
# its own heading. HEADING_HOLD=line brings Deva's original driver back exactly
# (line hold on dashes, heading hold on the braking runs).
#
#   A  dash:      max vx on flat and on uneven (6 cm bumps + potholes)
#   B  control:   drift (no heading hold), spin at +-max wz, turn at max vx +- max wz,
#                 backward at min vx, max vy (if nonzero), stop from max vx, random commands
#   C  payload:   10 / 15 / 20 / 25 kg x whole-robot COM shift {none, +-7 cm x, +-7 cm y,
#                 +14 cm z, corner (+7, +7, +14)} at max vx: Deva's original 114-run
#                 sweep. The judge caps the spec at 10 kg (16 Nov): SWEEP_PAYLOADS=10
#                 gives the 93-run in-spec sweep.
#   D  push:      250 N, 0.1 s: standing, half and max vx (left and right), outward in a
#                 turn, forward while braking, backward at max vx, three alternating
#   E  terrain:   uneven 4 / 8 cm, 10 cm bars, blocks, step, mixed chain, at max vx
#   F  friction:  mu 0.3 / 0.5 / 1.2, random patches 0.2-1.0, split-mu left / right,
#                 drop to mu 0.2 at speed then brake, turn on mu 0.3
#   G  sim2real:  latency 10 / 20 / 30 ms, obs noise + encoder bias, Kp / Kd x 0.8 / 1.2,
#                 torque x 0.8
#   H  stacked:   10 kg corner shift + 3 x 250 N + random friction + 20 ms + noise,
#                 on flat, uneven and bars
#
# Resumable: a run whose metrics.json exists is skipped (even if the args after -- changed,
# so use a new --out for a different set of extra args). Per-run output (metrics.json,
# timeseries, run.log) goes to <out>/<group>/<case>_s<seed>/; the summary is
# <out>/summary.md and <out>/summary.csv (scripts/_sweep_summary.py).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
[[ "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }
CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"

GROUPS_SEL="A,B,C,D,E,F,G,H"
SEEDS=3
JOBS="$(nproc 2>/dev/null || echo 4)"
OUT=""
DRY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --groups) GROUPS_SEL="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option: $1 (eval_scenario args go after --)" >&2; exit 2 ;;
  esac
done

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
# Heading hold of the dash / push / brake runs: off (judge, 16 Nov: the hidden sim
# eval has no heading control). Deva's original used line (dashes) and heading
# (braking runs).
HEADING_HOLD="${HEADING_HOLD:-off}"
case "$HEADING_HOLD" in off|line|heading) ;; *) echo "HEADING_HOLD must be off, line or heading" >&2; exit 2 ;; esac
# Braking runs: Deva's original held the heading there (line on everything else).
BRAKE_HOLD="$HEADING_HOLD"; [ "$HEADING_HOLD" = line ] && BRAKE_HOLD=heading
# Payload masses of group C: Deva's original 10 15 20 25 (114 runs); 10 = in spec (93).
SWEEP_PAYLOADS="${SWEEP_PAYLOADS:-10 15 20 25}"
RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/scenario_sweep_dhav1w/$RUN/$STEM}"

# ---- command limits from deploy.yaml (same lookup as sim2sim_mujoco_dhav1w) ----
DEPLOY_CFG=""
for ((i = 0; i < ${#EXTRA[@]}; i++)); do
  [[ "${EXTRA[$i]}" == "--deploy-cfg" ]] && DEPLOY_CFG="${EXTRA[$((i + 1))]:-}"
done
read -r VX_MAX VX_MIN VY_MAX WZ_MAX WZ_MIN VX_HALF MU_X0 < <("$PY" - "$CKPT" "$DEPLOY_CFG" <<'EOF'
import sys
from pathlib import Path
import yaml
ckpt, override = Path(sys.argv[1]), sys.argv[2]
cands = [Path(override)] if override else [ckpt.parent / "deploy.yaml", ckpt.parent / "params" / "deploy.yaml",
                                           ckpt.parent.parent / "params" / "deploy.yaml"]
path = next((p for p in cands if p.exists()), None)
if path is None:
    sys.exit(f"[sweep] no deploy.yaml next to {ckpt}")
lim = (yaml.unsafe_load(open(path)) or {}).get("twist_command") or {}
try:
    vx, vy, wz = (sorted(float(v) for v in lim[k]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
except KeyError as e:
    sys.exit(f"[sweep] {path} has no twist_command.{e.args[0]}")
if vx[1] <= 0:
    sys.exit(f"[sweep] {path}: lin_vel_x max is {vx[1]}, nothing to sweep")
# F/drop_and_brake: the low-mu strip starts where the robot is ~5 s in (at full speed).
mu_x0 = max(5.0 * vx[1], 1.0)
print(f"{vx[1]:g} {vx[0]:g} {vy[1]:g} {wz[1]:g} {wz[0]:g} {vx[1] / 2:g} {mu_x0:.2f}")
EOF
)
[[ -n "${VX_MAX:-}" ]] || exit 2

# ---- case list ----
# case GROUP NAME SEEDED ARGS...   (SEEDED=1: run --seeds seeds, else seed 0 only)
# The args after -- are appended to every case, so cases.tsv holds each run's full command.
CASES=()
case_() {
  local group="$1" name="$2" seeded="$3"; shift 3
  [[ ",$GROUPS_SEL," == *",$group,"* ]] || return 0
  local args; args="$(printf '%q ' "$@" "${EXTRA[@]}")"
  local n=1; [[ "$seeded" == 1 ]] && n="$SEEDS"
  for ((s = 0; s < n; s++)); do
    CASES+=("$group"$'\t'"$name"$'\t'"$s"$'\t'"$OUT/$group/${name}_s$s"$'\t'"$args")
  done
}

DASH=(--cmd-vel max 0 0 --distance 100 --heading-hold "$HEADING_HOLD")
TURN_L=(--cmd-vel max 0 max --duration 10)
TURN_R=(--cmd-vel max 0 min --duration 10)
# Braking: 8 s at max vx (long enough to reach it), then a zero command for 6 s.
STOP=(--cmd-schedule "0:max,0,0" "8:0,0,0" --duration 14)
PUSH=(--push-force 250 --push-dur 0.1)

# A. dash
case_ A dash_flat 0 "${DASH[@]}"
case_ A dash_uneven 1 "${DASH[@]}" --terrain uneven --terrain-height 0.06

# B. control
case_ B drift_no_hold 0 --cmd-vel max 0 0 --distance 100
case_ B spin_left 0 --cmd-vel 0 0 max --duration 10
case_ B spin_right 0 --cmd-vel 0 0 min --duration 10
case_ B turn_left 0 "${TURN_L[@]}"
case_ B turn_right 0 "${TURN_R[@]}"
case_ B backward 0 --cmd-vel min 0 0 --distance 30 --heading-hold "$HEADING_HOLD"
if awk "BEGIN{exit !($VY_MAX > 0)}"; then
  case_ B lateral 0 --cmd-vel 0 max 0 --duration 10
fi
case_ B stop_from_max 0 "${STOP[@]}" --heading-hold "$BRAKE_HOLD"
case_ B random_cmds 1 --cmd-random 3 5 --duration 30

# C. payload x whole-robot COM shift, at max vx. Default 10 / 15 / 20 / 25 kg (Deva's
# original); the judge's in-spec cap is 10 kg (16 Nov): SWEEP_PAYLOADS=10.
for kg in $SWEEP_PAYLOADS; do
  case_ C "m${kg}_none" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 0 0
  case_ C "m${kg}_x+7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0.07 0 0
  case_ C "m${kg}_x-7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift -0.07 0 0
  case_ C "m${kg}_y+7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 0.07 0
  case_ C "m${kg}_y-7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 -0.07 0
  case_ C "m${kg}_z+14" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 0 0.14
  case_ C "m${kg}_corner" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0.07 0.07 0.14
done

# D. pushes, 250 N for 0.1 s
case_ D stand_left 0 --cmd-vel 0 0 0 --duration 6 "${PUSH[@]}" --push-times 2 --push-side left
case_ D stand_right 0 --cmd-vel 0 0 0 --duration 6 "${PUSH[@]}" --push-times 2 --push-side right
case_ D half_left 1 --cmd-vel "$VX_HALF" 0 0 --distance 30 --heading-hold "$HEADING_HOLD" "${PUSH[@]}" --push-side left
case_ D half_right 1 --cmd-vel "$VX_HALF" 0 0 --distance 30 --heading-hold "$HEADING_HOLD" "${PUSH[@]}" --push-side right
case_ D max_left 1 "${DASH[@]}" "${PUSH[@]}" --push-side left
case_ D max_right 1 "${DASH[@]}" "${PUSH[@]}" --push-side right
# A left turn throws the body right: pushing right adds to it (and left for a right turn).
case_ D turn_left_out 0 "${TURN_L[@]}" "${PUSH[@]}" --push-times 5 --push-side right
case_ D turn_right_out 0 "${TURN_R[@]}" "${PUSH[@]}" --push-times 5 --push-side left
case_ D brake_front 0 "${STOP[@]}" --heading-hold "$BRAKE_HOLD" "${PUSH[@]}" \
  --push-times 8.3 --push-side front
case_ D max_back 1 "${DASH[@]}" "${PUSH[@]}" --push-side back
case_ D max_three 1 "${DASH[@]}" "${PUSH[@]}" --push-count 3 --push-side alternate

# E. terrain at max vx (uneven 6 cm is A/dash_uneven)
case_ E uneven_4cm 1 "${DASH[@]}" --terrain uneven --terrain-height 0.04
case_ E uneven_8cm 1 "${DASH[@]}" --terrain uneven --terrain-height 0.08
case_ E bars_10cm 1 "${DASH[@]}" --terrain bars --terrain-height 0.10
case_ E blocks_10cm 1 "${DASH[@]}" --terrain blocks --terrain-height 0.10
case_ E step_10cm 1 "${DASH[@]}" --terrain step --terrain-height 0.10
case_ E mixed 1 "${DASH[@]}" --terrain uneven bars blocks step

# F. friction at max vx
case_ F mu_0.3 0 "${DASH[@]}" --friction 0.3
case_ F mu_0.5 0 "${DASH[@]}" --friction 0.5
case_ F mu_1.2 0 "${DASH[@]}" --friction 1.2
case_ F patches 1 "${DASH[@]}" --friction-random 0.2 1.0 5
case_ F split_left_ice 0 "${DASH[@]}" --friction-lanes 0:2:0.2
case_ F split_right_ice 0 "${DASH[@]}" --friction-lanes=-2:0:0.2
# Full speed onto mu 0.2 at ~5 s, then brake on it at 10 s.
case_ F drop_and_brake 0 --cmd-schedule "0:max,0,0" "10:0,0,0" --duration 16 \
  --heading-hold "$BRAKE_HOLD" --friction-strips "$MU_X0:1000:0.2"
case_ F turn_mu_0.3 0 "${TURN_L[@]}" --friction 0.3

# G. sim-to-real at max vx, flat (0 ms latency is A/dash_flat)
case_ G latency_10ms 0 "${DASH[@]}" --latency-ms 10
case_ G latency_20ms 0 "${DASH[@]}" --latency-ms 20
case_ G latency_30ms 0 "${DASH[@]}" --latency-ms 30
case_ G noise_bias 1 "${DASH[@]}" --obs-noise 1 --encoder-bias 0.015
case_ G kp_0.8 0 "${DASH[@]}" --kp-scale 0.8
case_ G kp_1.2 0 "${DASH[@]}" --kp-scale 1.2
case_ G kd_0.8 0 "${DASH[@]}" --kd-scale 0.8
case_ G kd_1.2 0 "${DASH[@]}" --kd-scale 1.2
case_ G torque_0.8 0 "${DASH[@]}" --torque-scale 0.8

# H. stacked spec-level worst cases
STACK=(--payload-kg 10 --com-shift 0.07 0.07 0.14 "${PUSH[@]}" --push-count 3 --push-side alternate
       --friction-random 0.3 1.0 5 --latency-ms 20 --obs-noise 1 --encoder-bias 0.015)
case_ H stack_flat 1 "${DASH[@]}" "${STACK[@]}"
case_ H stack_uneven 1 "${DASH[@]}" "${STACK[@]}" --terrain uneven --terrain-height 0.06
case_ H stack_bars 1 "${DASH[@]}" "${STACK[@]}" --terrain bars --terrain-height 0.10

echo "[sweep] policy : $CKPT"
echo "[sweep] limits : vx [$VX_MIN, $VX_MAX] m/s, vy max $VY_MAX m/s, wz [$WZ_MIN, $WZ_MAX] rad/s (deploy.yaml)"
echo "[sweep] groups : $GROUPS_SEL, seeds $SEEDS, jobs $JOBS, heading hold $HEADING_HOLD (brakes $BRAKE_HOLD), payloads $SWEEP_PAYLOADS kg"
echo "[sweep] out    : $OUT"
echo "[sweep] runs   : ${#CASES[@]}"

if [[ "$DRY" == 1 ]]; then
  for c in "${CASES[@]}"; do
    IFS=$'\t' read -r g n s o a <<< "$c"
    printf '  %s/%-16s seed %s  %s\n' "$g" "$n" "$s" "$a"
  done
  exit 0
fi

mkdir -p "$OUT"
echo "$CKPT" > "$OUT/policy.txt"
printf '%s\n' "${CASES[@]}" > "$OUT/cases.tsv"

run_one() {
  local g="$1" n="$2" s="$3" o="$4" a="$5"
  local -a args
  eval "args=($a)"
  mkdir -p "$o"
  if OMP_NUM_THREADS=1 "$PY" scripts/eval_scenario_dhav1w.py --policy "$CKPT" --name "$n" --seed "$s" \
       --out "$o" "${args[@]}" > "$o/run.log" 2>&1; then
    echo "[sweep] done   $g/$n seed $s"
  else
    echo "[sweep] ERROR  $g/$n seed $s (see $o/run.log)"
  fi
}

start=$SECONDS
todo=0
for c in "${CASES[@]}"; do
  IFS=$'\t' read -r g n s o a <<< "$c"
  if [[ -f "$o/metrics.json" ]]; then
    continue
  fi
  todo=$((todo + 1))
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
  run_one "$g" "$n" "$s" "$o" "$a" &
done
wait || true
echo "[sweep] ran $todo runs ($(( ${#CASES[@]} - todo )) already done) in $(( SECONDS - start )) s"

"$PY" scripts/_sweep_summary.py "$OUT"
