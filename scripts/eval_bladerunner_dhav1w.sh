#!/usr/bin/env bash
# BLADE RUNNER TEST: 150 runs of one DHAV-1W policy before submission.
#
#   scripts/eval_bladerunner_dhav1w.sh <checkpoint.pt> [options] [-- extra args for every run]
#
#   --groups A,I,K   only these groups (default: all, A-G and I-O)
#   --seeds N        seeds for the cases with randomness in them (default 3; 3 gives 150 runs)
#   --jobs N         runs in parallel (default: number of cores)
#   --out DIR        output folder (default analysis/bladerunner_dhav1w/<run>/<checkpoint>)
#   --dry-run        list the runs and their count, run nothing
#
# = the scenario sweep (98 runs), run through scripts/eval_scenario_dhav1w.py exactly as
#   scripts/eval_scenario_dhav1w.sh runs it: groups A-G, without the 25 kg payloads
#   and the stacked group H (the 98 we score by)
#   A dash  B control  C payload 10/15/20 kg  D pushes  E terrain  F friction  G sim-to-real
# + 52 new runs through scripts/eval_bladerunner_dhav1w.py (new ground, inclines, ...):
#   I standing / zero calibration (6)   J ground types (14)   K inclines and plateaus (12)
#   L ridges (5)   M wet and ice (5)   N braking (6)   O extra robustness (4)
#
# Every speed comes from the checkpoint's deploy.yaml twist_command limits ("max" = its
# top forward speed). New-terrain dashes are 60 m from standing with the line-hold driver.
#
# A run PASSES when it does not fall (70 deg roll / pitch or the trunk touching the
# ground), completes its distance or duration (no progress for 5 s = stuck = fail), has
# no self collision, survives and recovers from every push, and (line-hold runs) never
# leaves the track: the judge of the _sweep_summary.py next to this script, the same
# one the scenario sweep uses. New runs that end with a zero command must also come to rest
# (under 0.15 m/s for 0.5 s), and the standing runs (I, zero_*) must hold the stance:
# drift <= 10 cm, yaw drift <= 5 deg, sinking <= 2.5 cm (scripts/_bladerunner_summary.py).
#
# Resumable: a run whose metrics.json exists is skipped. Per-run output goes to
# <out>/<group>/<case>_s<seed>/; the summary is <out>/summary.md and summary.csv.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
[[ "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }
CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"

GROUPS_SEL="A,B,C,D,E,F,G,I,J,K,L,M,N,O"
SEEDS=3
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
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
    *) echo "unknown option: $1 (scenario args go after --)" >&2; exit 2 ;;
  esac
done

PY="${PY:-python}"
RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/bladerunner_dhav1w/$RUN/$STEM}"

# ---- command limits from deploy.yaml (the sweep's lookup) ----
DEPLOY_CFG=""
for ((i = 0; i < ${#EXTRA[@]}; i++)); do
  [[ "${EXTRA[$i]}" == "--deploy-cfg" ]] && DEPLOY_CFG="${EXTRA[$((i + 1))]:-}"
done
read -r VX_MAX VX_MIN VY_MAX WZ_MAX WZ_MIN VX_HALF MU_X0 OIL_X1 < <("$PY" - "$CKPT" "$DEPLOY_CFG" <<'EOF'
import sys
from pathlib import Path
import yaml
ckpt, override = Path(sys.argv[1]), sys.argv[2]
cands = [Path(override)] if override else [ckpt.parent / "deploy.yaml", ckpt.parent / "params" / "deploy.yaml",
                                           ckpt.parent.parent / "params" / "deploy.yaml"]
path = next((p for p in cands if p.exists()), None)
if path is None:
    sys.exit(f"[bladerunner] no deploy.yaml next to {ckpt}")
lim = (yaml.unsafe_load(open(path)) or {}).get("twist_command") or {}
try:
    vx, vy, wz = (sorted(float(v) for v in lim[k]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
except KeyError as e:
    sys.exit(f"[bladerunner] {path} has no twist_command.{e.args[0]}")
if vx[1] <= 0:
    sys.exit(f"[bladerunner] {path}: lin_vel_x max is {vx[1]}, nothing to test")
# The low-mu strip of F/drop_and_brake and the oil strip of M/oil_strip start where the
# robot is ~5 s in at full speed.
mu_x0 = max(5.0 * vx[1], 1.0)
print(f"{vx[1]:g} {vx[0]:g} {vy[1]:g} {wz[1]:g} {wz[0]:g} {vx[1] / 2:g} {mu_x0:.2f} {mu_x0 + 1.5:.2f}")
EOF
)
[[ -n "${VX_MAX:-}" ]] || exit 2

# ---- case list ----
# case_ EVAL GROUP NAME SEEDED ARGS...   (EVAL base | br; SEEDED=1: --seeds seeds, else seed 0)
CASES=()
case_() {
  local ev="$1" group="$2" name="$3" seeded="$4"; shift 4
  [[ ",$GROUPS_SEL," == *",$group,"* ]] || return 0
  local args; args="$(printf '%q ' "$@" "${EXTRA[@]+"${EXTRA[@]}"}")"
  local n=1; [[ "$seeded" == 1 ]] && n="$SEEDS"
  for ((s = 0; s < n; s++)); do
    CASES+=("$group"$'\t'"$name"$'\t'"$s"$'\t'"$OUT/$group/${name}_s$s"$'\t'"$args"$'\t'"$ev")
  done
}
base() { case_ base "$@"; }
br() { case_ br "$@"; }

DASH=(--cmd-vel max 0 0 --distance 100 --heading-hold line)
TURN_L=(--cmd-vel max 0 max --duration 10)
TURN_R=(--cmd-vel max 0 min --duration 10)
STOP=(--cmd-schedule "0:max,0,0" "8:0,0,0" --duration 14)
PUSH=(--push-force 250 --push-dur 0.1)

# =====================  the scenario sweep: 98 runs (eval_scenario_dhav1w.py)  =====================
# A. dash
base A dash_flat 0 "${DASH[@]}"
base A dash_uneven 1 "${DASH[@]}" --terrain uneven --terrain-height 0.06
# B. control
base B drift_no_hold 0 --cmd-vel max 0 0 --distance 100
base B spin_left 0 --cmd-vel 0 0 max --duration 10
base B spin_right 0 --cmd-vel 0 0 min --duration 10
base B turn_left 0 "${TURN_L[@]}"
base B turn_right 0 "${TURN_R[@]}"
base B backward 0 --cmd-vel min 0 0 --distance 30 --heading-hold line
if awk "BEGIN{exit !($VY_MAX > 0)}"; then
  base B lateral 0 --cmd-vel 0 max 0 --duration 10
fi
base B stop_from_max 0 "${STOP[@]}" --heading-hold heading
base B random_cmds 1 --cmd-random 3 5 --duration 30
# C. payload x whole-robot COM shift, at max vx (10 / 15 / 20 kg; the sweep's 25 kg is left out)
for kg in 10 15 20; do
  base C "m${kg}_none" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 0 0
  base C "m${kg}_x+7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0.07 0 0
  base C "m${kg}_x-7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift -0.07 0 0
  base C "m${kg}_y+7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 0.07 0
  base C "m${kg}_y-7" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 -0.07 0
  base C "m${kg}_z+14" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0 0 0.14
  base C "m${kg}_corner" 0 "${DASH[@]}" --payload-kg "$kg" --com-shift 0.07 0.07 0.14
done
# D. pushes, 250 N for 0.1 s
base D stand_left 0 --cmd-vel 0 0 0 --duration 6 "${PUSH[@]}" --push-times 2 --push-side left
base D stand_right 0 --cmd-vel 0 0 0 --duration 6 "${PUSH[@]}" --push-times 2 --push-side right
base D half_left 1 --cmd-vel "$VX_HALF" 0 0 --distance 30 --heading-hold line "${PUSH[@]}" --push-side left
base D half_right 1 --cmd-vel "$VX_HALF" 0 0 --distance 30 --heading-hold line "${PUSH[@]}" --push-side right
base D max_left 1 "${DASH[@]}" "${PUSH[@]}" --push-side left
base D max_right 1 "${DASH[@]}" "${PUSH[@]}" --push-side right
base D turn_left_out 0 "${TURN_L[@]}" "${PUSH[@]}" --push-times 5 --push-side right
base D turn_right_out 0 "${TURN_R[@]}" "${PUSH[@]}" --push-times 5 --push-side left
base D brake_front 0 "${STOP[@]}" --heading-hold heading "${PUSH[@]}" --push-times 8.3 --push-side front
base D max_back 1 "${DASH[@]}" "${PUSH[@]}" --push-side back
base D max_three 1 "${DASH[@]}" "${PUSH[@]}" --push-count 3 --push-side alternate
# E. terrain at max vx
base E uneven_4cm 1 "${DASH[@]}" --terrain uneven --terrain-height 0.04
base E uneven_8cm 1 "${DASH[@]}" --terrain uneven --terrain-height 0.08
base E bars_10cm 1 "${DASH[@]}" --terrain bars --terrain-height 0.10
base E blocks_10cm 1 "${DASH[@]}" --terrain blocks --terrain-height 0.10
base E step_10cm 1 "${DASH[@]}" --terrain step --terrain-height 0.10
base E mixed 1 "${DASH[@]}" --terrain uneven bars blocks step
# F. friction at max vx
base F mu_0.3 0 "${DASH[@]}" --friction 0.3
base F mu_0.5 0 "${DASH[@]}" --friction 0.5
base F mu_1.2 0 "${DASH[@]}" --friction 1.2
base F patches 1 "${DASH[@]}" --friction-random 0.2 1.0 5
base F split_left_ice 0 "${DASH[@]}" --friction-lanes 0:2:0.2
base F split_right_ice 0 "${DASH[@]}" --friction-lanes=-2:0:0.2
base F drop_and_brake 0 --cmd-schedule "0:max,0,0" "10:0,0,0" --duration 16 \
  --heading-hold heading --friction-strips "$MU_X0:1000:0.2"
base F turn_mu_0.3 0 "${TURN_L[@]}" --friction 0.3
# G. sim-to-real at max vx, flat
base G latency_10ms 0 "${DASH[@]}" --latency-ms 10
base G latency_20ms 0 "${DASH[@]}" --latency-ms 20
base G latency_30ms 0 "${DASH[@]}" --latency-ms 30
base G noise_bias 1 "${DASH[@]}" --obs-noise 1 --encoder-bias 0.015
base G kp_0.8 0 "${DASH[@]}" --kp-scale 0.8
base G kp_1.2 0 "${DASH[@]}" --kp-scale 1.2
base G kd_0.8 0 "${DASH[@]}" --kd-scale 0.8
base G kd_1.2 0 "${DASH[@]}" --kd-scale 1.2
base G torque_0.8 0 "${DASH[@]}" --torque-scale 0.8

# =====================  Blade Runner: 52 new runs (eval_bladerunner_dhav1w.py)  =====================
D60=(--cmd-vel max 0 0 --distance 60 --heading-hold line)
STAND=(--cmd-vel 0 0 0)
HSTOP=("${STOP[@]}" --heading-hold heading)

# I. standing and zero calibration: zero command, the stance must hold (6)
br I zero_stand 0 "${STAND[@]}" --duration 30
br I zero_stand_pay20 0 "${STAND[@]}" --duration 30 --payload-kg 20
br I zero_stand_calib 0 "${STAND[@]}" --duration 30 --encoder-bias 0.03 --imu-bias-deg 2 2 --gyro-bias 0.02 0.02 0.01
br I zero_stand_uphill10 0 "${STAND[@]}" --duration 20 --incline-deg 10 0
br I zero_stand_cross10 0 "${STAND[@]}" --duration 20 --incline-deg 0 10
br I zero_stand_after_run 0 --cmd-schedule "0:max,0,0" "8:0,0,0" --duration 28 --heading-hold heading

# J. ground types at max vx, 60 m (14)
br J grass 1 "${D60[@]}" --terrain grass
br J grass_pay20 0 "${D60[@]}" --terrain grass --payload-kg 20
br J grass_wet 0 "${D60[@]}" --terrain grass_wet
br J rubble 1 "${D60[@]}" --terrain rubble
br J rubble_pay10 0 "${D60[@]}" --terrain rubble --payload-kg 10
br J gravel 1 "${D60[@]}" --terrain gravel
br J sand 0 "${D60[@]}" --terrain sand
br J concrete 0 "${D60[@]}" --terrain concrete

# K. inclines (gravity tilted: an inclined plane under the whole run) and plateaus, max vx (12)
br K lateral_5_left 0 "${D60[@]}" --incline-deg 0 5
br K lateral_5_right 0 "${D60[@]}" --incline-deg 0 -5
br K lateral_10_left 0 "${D60[@]}" --incline-deg 0 10
br K lateral_10_pay20 0 "${D60[@]}" --incline-deg 0 10 --payload-kg 20
br K uphill_5 0 "${D60[@]}" --incline-deg 5 0
br K downhill_5 0 "${D60[@]}" --incline-deg -5 0
br K uphill_10 0 "${D60[@]}" --incline-deg 10 0
br K downhill_10 0 "${D60[@]}" --incline-deg -10 0
br K diagonal_7up_5side 0 "${D60[@]}" --incline-deg 7 5
br K plateau_10deg 0 "${D60[@]}" --terrain slope --slope-deg 10
br K plateau_15deg 0 "${D60[@]}" --terrain slope --slope-deg 15
br K plateau_10deg_pay20 0 "${D60[@]}" --terrain slope --slope-deg 10 --payload-kg 20

# L. ridges, max vx, 60 m (5)
br L ridges_5cm 1 "${D60[@]}" --terrain ridges
br L ridges_diagonal 0 "${D60[@]}" --terrain ridges_diag
br L ruts 0 "${D60[@]}" --terrain ruts

# M. wet and ice (5)
br M wet_mu0.4 0 "${D60[@]}" --friction 0.4
br M ice_mu0.15 0 "${D60[@]}" --friction 0.15
br M ice_patches 0 "${D60[@]}" --friction-random 0.08 0.3 2
br M ice_turn 0 --cmd-vel "$VX_HALF" 0 max --duration 10 --friction 0.15
br M oil_strip 0 "${DASH[@]}" --friction-strips "$MU_X0:$OIL_X1:0.05"

# N. braking: 8 s at max vx, then stop (6)
br N brake_pay20 0 "${HSTOP[@]}" --payload-kg 20
br N brake_downhill_5 0 "${HSTOP[@]}" --incline-deg -5 0
br N brake_wet 0 "${HSTOP[@]}" --friction 0.4
br N brake_uneven 0 "${HSTOP[@]}" --terrain uneven --terrain-height 0.06
br N flip_to_reverse 0 --cmd-schedule "0:max,0,0" "8:min,0,0" --duration 14 --heading-hold heading
br N stop_go 0 --cmd-schedule "0:max,0,0" "6:0,0,0" "10:max,0,0" "16:0,0,0" "20:max,0,0" "26:0,0,0" \
  --duration 32 --heading-hold heading

# O. extra robustness (4)
br O crosswind_30N 0 "${D60[@]}" --wind 0 30 0
br O weak_leg_FL60 0 "${D60[@]}" --leg-torque-scale FL 0.6
br O imu_bias_run 0 "${D60[@]}" --imu-bias-deg 2 2 --gyro-bias 0.02 0.02 0.01
br O endurance_300m 0 --cmd-vel max 0 0 --distance 300 --heading-hold line \
  --terrain grass gravel rubble sand concrete ridges flat --segment-len 20

echo "[bladerunner] policy : $CKPT"
echo "[bladerunner] limits : vx [$VX_MIN, $VX_MAX] m/s, vy max $VY_MAX m/s, wz [$WZ_MIN, $WZ_MAX] rad/s (deploy.yaml)"
echo "[bladerunner] groups : $GROUPS_SEL, seeds $SEEDS, jobs $JOBS"
echo "[bladerunner] out    : $OUT"
echo "[bladerunner] runs   : ${#CASES[@]}"

if [[ "$DRY" == 1 ]]; then
  k=0
  for c in "${CASES[@]}"; do
    IFS=$'\t' read -r g n s o a ev <<< "$c"
    k=$((k + 1))
    printf '%4d  %s/%-22s seed %s  [%s]  %s\n' "$k" "$g" "$n" "$s" "$ev" "$a"
  done
  exit 0
fi

mkdir -p "$OUT"
echo "$CKPT" > "$OUT/policy.txt"
printf '%s\n' "${CASES[@]}" > "$OUT/cases.tsv"

run_one() {
  local g="$1" n="$2" s="$3" o="$4" a="$5" ev="$6"
  local -a args
  eval "args=($a)"
  local script=scripts/eval_scenario_dhav1w.py
  [[ "$ev" == br ]] && script=scripts/eval_bladerunner_dhav1w.py
  mkdir -p "$o"
  if OMP_NUM_THREADS=1 "$PY" "$script" --policy "$CKPT" --name "$n" --seed "$s" \
       --out "$o" --no-plot "${args[@]}" > "$o/run.log" 2>&1; then
    echo "[bladerunner] done   $g/$n seed $s"
  else
    echo "[bladerunner] ERROR  $g/$n seed $s (see $o/run.log)"
  fi
}

start=$SECONDS
todo=0
for c in "${CASES[@]}"; do
  IFS=$'\t' read -r g n s o a ev <<< "$c"
  [[ -f "$o/metrics.json" ]] && continue
  todo=$((todo + 1))
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 0.3; done
  run_one "$g" "$n" "$s" "$o" "$a" "$ev" &
done
wait || true
echo "[bladerunner] ran $todo runs ($(( ${#CASES[@]} - todo )) already done) in $(( SECONDS - start )) s"

"$PY" scripts/_bladerunner_summary.py "$OUT"
