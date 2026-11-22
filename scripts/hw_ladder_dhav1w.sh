#!/usr/bin/env bash
# Hardware-like speed ladder for one policy: 100 m dashes from standing at
# several stick limits, in a world closer to the real robot than Deva's sweep:
#   motors x0.85 / x0.90, latency 20-40 ms, joint derating near the stops
#   (kp x0.3 within 0.05 rad of a joint limit; judge 10 / 17 Nov), grass
#   friction 0.5, with and without 10 kg, on flat and on 6 cm uneven ground.
#
#   scripts/hw_ladder_dhav1w.sh <policy_jit.pt> [--limits "5.5 6.0 6.5 7.0"] [--seeds 3]
#                               [--jobs N] [--out DIR] [--video] [--leg-curve linear|measured]
#
# --leg-curve measured: the judge's dyno leg curve (21 Nov, scripts/_actuator.py)
# instead of the linear DC-motor line; the x0.85 / x0.90 motors scale it.
#
# Per run: scripts/eval_scenario_dhav1w.py (metrics.json). Summary per limit:
# scripts/_hw_ladder_summary.py -> <out>/summary.md. Heading hold off.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO"
[[ $# -ge 1 ]] || { sed -n '2,14p' "$0"; exit 2; }
P="$(readlink -f "$1")"; shift
LIMITS="5.5 6.0 6.5 7.0"; SEEDS=3; JOBS="$(nproc)"; OUT=""; VIDEO=0; LEG_CURVE=linear
while [[ $# -gt 0 ]]; do case "$1" in
  --limits) LIMITS="$2"; shift 2 ;; --seeds) SEEDS="$2"; shift 2 ;; --jobs) JOBS="$2"; shift 2 ;;
  --out) OUT="$2"; shift 2 ;; --video) VIDEO=1; shift ;; --leg-curve) LEG_CURVE="$2"; shift 2 ;;
  *) echo "unknown $1" >&2; exit 2 ;; esac; done
OUT="${OUT:-$REPO/analysis/hw_ladder/$(basename "$(dirname "$P")")_$(basename "${P%.*}")}"
mkdir -p "$OUT"; echo "$P" > "$OUT/policy.txt"; echo "$LEG_CURVE" > "$OUT/leg_curve.txt"
HW=(--latency-ms 20 40 --derate-margin 0.05 --derate-kp-scale 0.3 --friction 0.5 --heading-hold off --leg-curve "$LEG_CURVE")
CMDS=()
for V in $LIMITS; do
  for TQ in 0.85 0.90; do
    for PL in 0 10; do
      for TR in flat uneven; do
        TA=(); [[ $TR == uneven ]] && TA=(--terrain uneven --terrain-height 0.06)
        PA=(); [[ $PL == 10 ]] && PA=(--payload-kg 10)
        for ((s = 0; s < SEEDS; s++)); do
          D="$OUT/v$V/t${TQ}_p${PL}_${TR}_s$s"
          CMDS+=("$D|--cmd-vel $V 0 0 --distance 100 --torque-scale $TQ --seed $s ${TA[*]} ${PA[*]} ${HW[*]}")
        done
      done
    done
  done
  if [[ $VIDEO == 1 ]]; then
    CMDS+=("$OUT/v$V/video_p10_flat|--cmd-vel $V 0 0 --distance 100 --torque-scale 0.85 --seed 0 --payload-kg 10 ${HW[*]} --video")
  fi
done
echo "[hw_ladder] policy $P"; echo "[hw_ladder] limits $LIMITS, seeds $SEEDS, runs ${#CMDS[@]}, jobs $JOBS, leg curve $LEG_CURVE"
run_one() {
  local d="${1%%|*}" a="${1#*|}"; mkdir -p "$d"
  [[ -f "$d/metrics.json" ]] && return 0
  OMP_NUM_THREADS=1 python scripts/eval_scenario_dhav1w.py --policy "$P" --name "$(basename "$d")" --out "$d" $a \
    > "$d/run.log" 2>&1 || echo "[hw_ladder] ERROR $d"
}
export -f run_one; export P
printf '%s\n' "${CMDS[@]}" | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
python scripts/_hw_ladder_summary.py "$OUT"
