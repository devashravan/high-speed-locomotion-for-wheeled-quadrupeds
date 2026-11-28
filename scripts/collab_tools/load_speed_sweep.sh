#!/usr/bin/env bash
# Mars: falls vs command speed for 10 kg (whole-robot COM z +0.14, centred / x+7) on 10 cm uneven.
# Seeds 200-209 (not the 100-119 holdout). Usage: load_speed_sweep.sh <jit> <out_dir> [law=measured] [jobs=14]
set -u
P="$1"; O="$2"; L="${3:-measured}"; J="${4:-14}"; mkdir -p "$O"
STAMP="$(sha256sum "$P" | cut -c1-16) $L ${LSS_SPEEDS:-} ${LSS_EXTRA:-} ts=${LSS_TS:-}"
if [ ! -f "$O/STAMP" ] || [ "$(cat "$O/STAMP")" != "$STAMP" ]; then rm -rf "${O:?}"/*; fi   # r39: unstamped = stale
echo "$STAMP" > "$O/STAMP"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
PY="$HOME/venvs/dhav/bin/python"
CASES=()
# LSS_SPEEDS / LSS_EXTRA (e.g. "--pothole-depth 0" = bumps only) optional
for V in ${LSS_SPEEDS:-3.0 3.5 4.0 4.5 5.0 5.5 6.0}; do
  for s in $(seq 200 209); do
    CASES+=("payC_v${V}_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve $L --payload-kg 10 --com-shift 0 0 0.14 --seed $s ${LSS_EXTRA:-}")
    CASES+=("payF_v${V}_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve $L --payload-kg 10 --com-shift 0.07 0 0.14 --seed $s ${LSS_EXTRA:-}")
  done
done
run_case() {
  local spec="$1"; local n="${spec%%|*}"; local a="${spec#*|}"
  [ -f "$O/$n/metrics.json" ] && { [ -z "${LSS_TS:-}" ] || [ -f "$O/$n/timeseries.npz" ]; } && return 0
  local ts="--no-timeseries"; [ -n "${LSS_TS:-}" ] && ts=""       # LSS_TS=1: keep timeseries (load gate)
  # shellcheck disable=SC2086
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$n" --out "$O/$n" --heading-hold off --no-plot $ts $a > "$O/$n.log" 2>&1
}
for spec in "${CASES[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
  run_case "$spec" &
done
wait
"$PY" - "$O" <<'EOF'
import json, os, sys, re, collections
o = sys.argv[1]; tab = collections.defaultdict(lambda: [0, 0, 0])
for n in sorted(os.listdir(o)):
    m = re.match(r"(pay[CF])_v([\d.]+)_s\d+$", n)
    if not m or not os.path.isfile(os.path.join(o, n, "metrics.json")):
        continue
    d = json.load(open(os.path.join(o, n, "metrics.json")))["metrics"]
    k = (m.group(1), float(m.group(2))); t = tab[k]
    t[0] += 1
    t[1] += int(bool(d.get("fell", False)))
    t[2] += int(bool(d.get("self_collision", False)))
for k in sorted(tab):
    n, f, c = tab[k]
    print(f"{k[0]} v{k[1]:.1f}: runs {n} falls {f} self_contact {c}")
EOF
