#!/usr/bin/env bash
# Mars: xTerra review-meet rubric audit (collab/XTERRA_REVIEW_MEET.md) for one checkpoint, flat ground, timeseries kept.
# Cases x seeds 0-2: stand still; stand 2 s then step to vx 2 / 4 / 6 (onset, launch nosedive, steady posture, yawing
# on pure vx, leg use, smoothness, COT); vy +-0.5; wz 1.0 in place and at 3 m/s; 4 m/s then hard stop; 10 kg on top
# (whole-COM z +14 cm) centred at 4 m/s and x +7 cm at 6 m/s; rolling launch to 6 m/s with / without 10 kg x +7
# (step audit only). AUD_EXTRA="--ramp-s 1.0" slews every command. Reduce with deploy_audit.py <dir> [<dir> ...].
# Usage: deploy_audit.sh <jit> <out> [law=measured] [jobs=14]
set -u
P="$1"; O="$2"; L="${3:-measured}"; J="${4:-14}"; mkdir -p "$O"
# Reuse earlier records only for the same checkpoint file, law and extra args (Codex r38).
STAMP="$(sha256sum "$P" | cut -c1-16) $L ${AUD_EXTRA:-}"
if [ ! -f "$O/STAMP" ] || [ "$(cat "$O/STAMP")" != "$STAMP" ]; then rm -rf "${O:?}"/*; fi   # r39: unstamped = stale
echo "$STAMP" > "$O/STAMP"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
PY="$HOME/venvs/dhav/bin/python"
CASES=()
for s in 0 1 2; do
  CASES+=("stand_s$s|--cmd-vel 0 0 0 --duration 10 --seed $s")
  for V in 2 4 6; do CASES+=("vx${V}_s$s|--cmd-schedule 0:0,0,0 2:$V,0,0 --duration 14 --seed $s"); done
  CASES+=("vyp_s$s|--cmd-schedule 0:0,0,0 1:0,0.5,0 --duration 8 --seed $s")
  CASES+=("vym_s$s|--cmd-schedule 0:0,0,0 1:0,-0.5,0 --duration 8 --seed $s")
  CASES+=("wz0_s$s|--cmd-schedule 0:0,0,0 1:0,0,1.0 --duration 8 --seed $s")
  CASES+=("wz3_s$s|--cmd-schedule 0:0,0,0 1:3,0,0 4:3,0,1.0 --duration 10 --seed $s")
  CASES+=("stop_s$s|--cmd-schedule 0:0,0,0 1:4,0,0 7:0,0,0 --duration 11 --seed $s")
  CASES+=("load4_s$s|--cmd-schedule 0:0,0,0 2:4,0,0 --duration 12 --payload-kg 10 --com-shift 0 0 0.14 --seed $s")
  CASES+=("loadF6_s$s|--cmd-schedule 0:0,0,0 2:6,0,0 --duration 12 --payload-kg 10 --com-shift 0.07 0 0.14 --seed $s")
  if [ -z "${AUD_EXTRA:-}" ]; then
    # Rolling launch (Codex r37): 0.5 s to 3 m/s, hold 1 s, 1 s ramp to 6 (two 0.5 s slews), with and without
    # 10 kg x +7 cm. Only in the step audit: these cases carry their own --ramp-s.
    ROLL="--cmd-schedule 0:0,0,0 2:3,0,0 3.5:4.5,0,0 4:6,0,0 --ramp-s 0.5 --duration 13"
    CASES+=("roll6_s$s|$ROLL --seed $s")
    CASES+=("rollF6_s$s|$ROLL --payload-kg 10 --com-shift 0.07 0 0.14 --seed $s")
  fi
done
run_case() {
  local spec="$1"; local n="${spec%%|*}"; local a="${spec#*|}"
  [ -f "$O/$n/metrics.json" ] && [ -f "$O/$n/timeseries.npz" ] && return 0
  # shellcheck disable=SC2086
  # AUD_EXTRA (optional): extra evaluator args for every case, e.g. "--ramp-s 1.0" (command slew)
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$n" --out "$O/$n" --heading-hold off --no-plot \
      --leg-curve "$L" $a ${AUD_EXTRA:-} > "$O/$n.log" 2>&1
}
for spec in "${CASES[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
  run_case "$spec" &
done
wait
echo "audit done: $(ls "$O"/*/metrics.json 2>/dev/null | wc -l) records"
