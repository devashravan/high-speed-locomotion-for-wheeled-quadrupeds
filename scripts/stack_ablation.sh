#!/usr/bin/env bash
# One-factor-out diagnosis of the stacked scenarios (group H of the scenario sweep): the full stack, the
# stack with each factor removed, and the terrain alone, on uneven ground and on bars, several seeds.
# The report (8.1) asks for this before any stacked-disturbance curriculum is designed: every single factor
# passes in the sweep and stack_flat passes, but stack_uneven / stack_bars fail, and a local single-seed run
# of stack_uneven passed where the server run fell, so the factor behind the failures is unknown.
#
#   scripts/stack_ablation.sh <policy_jit.pt> <deploy.yaml> [--seeds "0 1 2"] [--out DIR] [--jobs N]
#
# Output: <out>/<terrain>_s<seed>_<variant>/metrics.json and <out>/summary.txt (one line per run).
# Variants: full, nopayload, nopush, nofric, nolat, nonoise, terrain (terrain only).
# Use the sweep's deploy.yaml (vx limit 5.5) and the same actuator model as the sweep you compare with.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLICY="${1:?policy}"; DEPLOY="${2:?deploy.yaml}"; shift 2
SEEDS="0 1 2"; OUT="analysis/stack_ablation/$(basename "${POLICY%.*}")"; JOBS=2; PY="${PY:-python}"
while [ $# -gt 0 ]; do
  case "$1" in
    --seeds) SEEDS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    *) echo "bad arg $1" >&2; exit 2;;
  esac
done
mkdir -p "$OUT"
PAY="--payload-kg 10 --com-shift 0.07 0.07 0.14"
PUSH="--push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate"
FRIC="--friction-random 0.3 1.0 5"
LAT="--latency-ms 20"
NOI="--obs-noise 1 --encoder-bias 0.015"
declare -A VAR=(
  [full]="$PAY $PUSH $FRIC $LAT $NOI"
  [nopayload]="$PUSH $FRIC $LAT $NOI"
  [nopush]="$PAY $FRIC $LAT $NOI"
  [nofric]="$PAY $PUSH $LAT $NOI"
  [nolat]="$PAY $PUSH $FRIC $NOI"
  [nonoise]="$PAY $PUSH $FRIC $LAT"
  [terrain]=""
)
jobs_list=()
for terr in "uneven 0.06" "bars 0.10"; do
  set -- $terr; t=$1; h=$2
  for seed in $SEEDS; do
    for v in full nopayload nopush nofric nolat nonoise terrain; do
      d="$OUT/${t}_s${seed}_${v}"
      [ -f "$d/metrics.json" ] && continue
      jobs_list+=("$PY scripts/eval_scenario_dhav1w.py --policy $POLICY --deploy-cfg $DEPLOY --cmd-vel max 0 0 --distance 100 --heading-hold line --no-plot --terrain $t --terrain-height $h --seed $seed ${VAR[$v]} --out $d")
    done
  done
done
[ ${#jobs_list[@]} -gt 0 ] && printf '%s\n' "${jobs_list[@]}" | xargs -P "$JOBS" -I{} bash -c '{}' > "$OUT/run.log" 2>&1
"$PY" - "$OUT" <<'PYEOF' | tee "$OUT/summary.txt"
import glob, json, os, sys

for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", "metrics.json"))):
    m = json.load(open(p))["metrics"]
    n = os.path.basename(os.path.dirname(p))
    if m["fell"]:
        why = "FELL (%s)" % m["fall_cause"]
    elif m["self_collision"]:
        why = "self-collision %.2fs" % m["self_collision_s"]
    else:
        why = "ok"
    dash = m["dash_time_s"]
    print("%-30s %-26s dash %-6s vx_held %.2f tilt %.1f" % (n, why, None if not dash else round(dash, 1), m["vx_held"], m["tilt_peak_deg"]))
PYEOF
