#!/usr/bin/env bash
# Judge-gate eval for one DHAV-1W policy, beside Deva's scenario sweep
# (scripts/eval_scenario_dhav1w.sh). It checks what the judges listed in the
# xTerra review meet (23 Nov, "XTerra Robotics Review Meet.pdf") and how well the
# policy tracks every in-range command from standstill to its deploy.yaml top
# speed, then runs 100 m field dashes:
#
#   S  stance:    10 s standing still (drift, stance hold, posture); a 250 N kick
#                 while standing
#   X  vx ladder: forward 0 -> max vx in VX_STEP steps held HOLD_S each (tracking,
#                 yaw during pure vx, height, tilt, placement, contact force and CoT
#                 per speed, nosedive on every step up); backward 0 -> min vx
#   Y  yaw:       at 0, 25, 50, 75, 100 % of max vx, left and right, wz at the safe
#                 envelope min(max wz, LAT_ACC / vx) (commands beyond it are out of
#                 the trained range and not judged)
#   L  lateral:   vy +-max at vx 0 and at min(1, max vx / 2) (sideways tilt, vy tracking)
#   F  friction:  spin +-max wz and a left turn at half speed, at mu 1.2 and 1.5
#                 (yaw that only works on low friction is a flat-out fail)
#   K  kick:      250 N left / right kick at half speed (recovery, vy after a kick)
#   R  field:     100 m dash from standing at max vx, no heading hold, on flat and on
#                 uneven field ground up to 5 and 10 cm, at each friction in FIELD_MU
#
#   scripts/eval_judge_dhav1w.sh <policy_jit.pt> [--seeds 3] [--jobs N] [--out DIR]
#                                [--groups S,X,Y,L,F,K,R] [--dry-run] [-- extra eval_scenario args]
#
# Env: VX_STEP (0.5 m/s), HOLD_S (4 s), LAT_ACC (2.5 m/s^2), FIELD_MU ("0.4 0.8 1.2"), PY.
# Every speed comes from the policy's deploy.yaml twist_command, as in Deva's sweep.
# No payload above 10 kg is used, so every run here is IN SPEC.
#
# Per run: scripts/eval_scenario_dhav1w.py (metrics.json + timeseries.npz) under
# <out>/<group>/<case>_s<seed>/. Report: scripts/_judge_report.py ->
# <out>/judge_report.md and judge_checks.csv; exit 1 if any judge check FAILs.
# Resumable: runs with a metrics.json are skipped.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
[[ "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }
CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"

GROUPS_SEL="S,X,Y,L,F,K,R"; SEEDS=3; JOBS="$(nproc 2>/dev/null || echo 4)"; OUT=""; DRY=0; EXTRA=()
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

PY="${PY:-python}"
VX_STEP="${VX_STEP:-0.5}"; HOLD_S="${HOLD_S:-4}"; LAT_ACC="${LAT_ACC:-2.5}"; FIELD_MU="${FIELD_MU:-0.4 0.8 1.2}"
RUN="$(basename "$(dirname "$CKPT")")"; STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/judge_eval_dhav1w/$RUN/$STEM}"

DEPLOY_CFG=""
for ((i = 0; i < ${#EXTRA[@]}; i++)); do
  [[ "${EXTRA[$i]}" == "--deploy-cfg" ]] && DEPLOY_CFG="${EXTRA[$((i + 1))]:-}"
done

# ---- case list, built from deploy.yaml limits: lines "GROUP<TAB>NAME<TAB>SEEDED<TAB>ARG ARG ..." ----
mapfile -t SPECS < <("$PY" - "$CKPT" "$DEPLOY_CFG" "$VX_STEP" "$HOLD_S" "$LAT_ACC" "$FIELD_MU" <<'PYEOF'
import sys
from pathlib import Path
import yaml
ckpt, override = Path(sys.argv[1]), sys.argv[2]
step, hold, lat, field_mu = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6].split()
cands = [Path(override)] if override else [ckpt.parent / "deploy.yaml", ckpt.parent / "params" / "deploy.yaml",
                                           ckpt.parent.parent / "params" / "deploy.yaml"]
path = next((p for p in cands if p.exists()), None)
if path is None:
    sys.exit(f"[judge] no deploy.yaml next to {ckpt}")
lim = (yaml.unsafe_load(open(path)) or {}).get("twist_command") or {}
vx, vy, wz = (sorted(float(v) for v in lim[k]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
VX, VXMIN, VY, WZ = vx[1], vx[0], vy[1], wz[1]
f = lambda x: f"{x:.3g}"
env = lambda v: min(WZ, lat / abs(v)) if abs(v) > 1e-6 else WZ
print(f"#LIMITS vx [{f(VXMIN)}, {f(VX)}] vy {f(VY)} wz {f(WZ)} (deploy.yaml {path}); envelope min(wz, {lat:g}/vx)")
def case(g, name, seeded, *args):
    print("\t".join([g, name, str(int(seeded)), " ".join(str(a) for a in args)]))
# S
case("S", "stand_still", 0, "--cmd-vel", 0, 0, 0, "--duration", 10)
case("S", "stand_kick", 0, "--cmd-vel", 0, 0, 0, "--duration", 8, "--push-force", 250, "--push-dur", 0.1,
     "--push-times", 3, "--push-side", "left")
# X: forward ladder up to VX (VX itself always included), then a stop
n = max(1, int(VX / step + 1e-9)); speeds = [round(step * k, 3) for k in range(1, n + 1)]
if VX - speeds[-1] > 1e-6:
    speeds.append(VX)
sched = [f"{hold * i:g}:{f(v)},0,0" for i, v in enumerate(speeds)] + [f"{hold * len(speeds):g}:0,0,0"]
case("X", "ladder_fwd", 0, "--cmd-schedule", *sched, "--duration", f"{hold * (len(speeds) + 1):g}")
if VXMIN < -1e-6:
    back = [VXMIN / 2, VXMIN]
    sched = [f"{hold * i:g}:{f(v)},0,0" for i, v in enumerate(back)] + [f"{hold * len(back):g}:0,0,0"]
    case("X", "ladder_back", 0, "--cmd-schedule", *sched, "--duration", f"{hold * (len(back) + 1):g}")
# Y: yaw at speed, inside the envelope
for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
    v = round(frac * VX, 3); w = env(v)
    for side, sgn in (("L", 1), ("R", -1)):
        if v == 0:
            case("Y", f"yaw_v0_{side}", 0, "--cmd-vel", 0, 0, f(sgn * w), "--duration", 8)
        else:
            case("Y", f"yaw_v{int(frac * 100)}_{side}", 0, "--cmd-schedule", f"0:{f(v)},0,0",
                 f"3:{f(v)},0,{f(sgn * w)}", "--duration", 9)
# L: lateral
if VY > 1e-6:
    for vx0 in (0.0, round(min(1.0, VX / 2), 3)):
        for side, sgn in (("L", 1), ("R", -1)):
            case("L", f"vy_vx{f(vx0)}_{side}", 0, "--cmd-schedule", f"0:{f(vx0)},0,0",
                 f"3:{f(vx0)},{f(sgn * VY)},0", "--duration", 9)
# F: yaw at high friction
for mu in (1.2, 1.5):
    case("F", f"mu{mu:g}_spin_L", 0, "--cmd-vel", 0, 0, f(WZ), "--duration", 8, "--friction", mu)
    case("F", f"mu{mu:g}_spin_R", 0, "--cmd-vel", 0, 0, f(-WZ), "--duration", 8, "--friction", mu)
    v = round(VX / 2, 3)
    case("F", f"mu{mu:g}_turn_L", 0, "--cmd-schedule", f"0:{f(v)},0,0", f"3:{f(v)},0,{f(env(v))}",
         "--duration", 9, "--friction", mu)
# K: kicks while moving
v = round(VX / 2, 3)
for side in ("left", "right"):
    case("K", f"kick_half_{side}", 0, "--cmd-vel", f(v), 0, 0, "--duration", 10, "--push-force", 250,
         "--push-dur", 0.1, "--push-times", 4, "--push-side", side)
# R: 100 m field dashes
for mu in field_mu:
    case("R", f"dash_mu{mu}_flat", 0, "--cmd-vel", "max", 0, 0, "--distance", 100, "--heading-hold", "off",
         "--friction", mu)
    for h in (0.05, 0.10):
        case("R", f"dash_mu{mu}_uneven{int(round(h * 100))}cm", 1, "--cmd-vel", "max", 0, 0, "--distance", 100,
             "--heading-hold", "off", "--friction", mu, "--terrain", "uneven", "--terrain-height", h)
PYEOF
)
[[ ${#SPECS[@]} -gt 1 ]] || exit 2

CASES=(); LIMITS=""
for line in "${SPECS[@]}"; do
  if [[ "$line" == "#LIMITS"* ]]; then LIMITS="${line#\#LIMITS }"; continue; fi
  IFS=$'\t' read -r g name seeded argstr <<< "$line"
  [[ ",$GROUPS_SEL," == *",$g,"* ]] || continue
  read -r -a arr <<< "$argstr"
  args="$(printf '%q ' "${arr[@]}" "${EXTRA[@]}")"
  n=1; [[ "$seeded" == 1 ]] && n="$SEEDS"
  for ((s = 0; s < n; s++)); do
    CASES+=("$g"$'\t'"$name"$'\t'"$s"$'\t'"$OUT/$g/${name}_s$s"$'\t'"$args")
  done
done

echo "[judge] policy : $CKPT"
echo "[judge] limits : $LIMITS"
echo "[judge] groups : $GROUPS_SEL, seeds $SEEDS, jobs $JOBS, ladder step $VX_STEP m/s x ${HOLD_S} s, field mu $FIELD_MU"
echo "[judge] out    : $OUT"
echo "[judge] runs   : ${#CASES[@]} (all in spec)"

if [[ "$DRY" == 1 ]]; then
  for c in "${CASES[@]}"; do IFS=$'\t' read -r g n s o a <<< "$c"; printf '  %s/%-22s seed %s  %s\n' "$g" "$n" "$s" "$a"; done
  exit 0
fi

mkdir -p "$OUT"; echo "$CKPT" > "$OUT/policy.txt"; echo "$LIMITS" > "$OUT/limits.txt"
printf '%s\n' "${CASES[@]}" > "$OUT/cases.tsv"

run_one() {
  local g="$1" n="$2" s="$3" o="$4" a="$5"; local -a args; eval "args=($a)"; mkdir -p "$o"
  if OMP_NUM_THREADS=1 "$PY" scripts/eval_scenario_dhav1w.py --policy "$CKPT" --name "$n" --seed "$s" \
       --out "$o" --no-plot "${args[@]}" > "$o/run.log" 2>&1; then
    echo "[judge] done   $g/$n seed $s"
  else
    echo "[judge] ERROR  $g/$n seed $s (see $o/run.log)"
  fi
}

start=$SECONDS; todo=0
for c in "${CASES[@]}"; do
  IFS=$'\t' read -r g n s o a <<< "$c"
  [[ -f "$o/metrics.json" ]] && continue
  todo=$((todo + 1))
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
  run_one "$g" "$n" "$s" "$o" "$a" &
done
wait || true
echo "[judge] ran $todo runs ($(( ${#CASES[@]} - todo )) already done) in $(( SECONDS - start )) s"

"$PY" scripts/_judge_report.py "$OUT"
