#!/usr/bin/env bash
# Mars: seed expansion for finalists (the 32-case suite has 1 seed per terrain case).
# blocks 10 cm and uneven 10 cm at V, seeds 5-19; blocks at 0.6 V seeds 3-9; centred / x+7 top payload on uneven
# 10 cm seeds 0-4; loaded shoves at V with the payload centred / x+7 / x-7, push phase 4.0 / 4.3 / 4.6 s.
# Usage: ps_seeds.sh <jit> <out_dir> [V=6.0] [jobs=14]
set -u
P="$1"; O="$2"; V="${3:-6.0}"; J="${4:-14}"; mkdir -p "$O"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
PY="$HOME/venvs/dhav/bin/python"
V6=$("$PY" -c "print(round(0.6*$V, 2))")
CASES=()
add() { CASES+=("$*"); }
for s in $(seq 5 19); do
  add "blocks_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain blocks --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --seed $s"
  add "uneven_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --seed $s"
done
for s in $(seq 3 9); do
  add "blocks_slow_s$s|--cmd-vel $V6 0 0 --distance 60 --runup 20 --terrain blocks --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --seed $s"
done
for s in 0 1 2 3 4; do
  add "payC_uneven_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift 0 0 0.14 --seed $s"
  add "payF_uneven_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift 0.07 0 0.14 --seed $s"
done
for c in "0 0 0.14:C" "0.07 0 0.14:F" "-0.07 0 0.14:B"; do for t in 4.0 4.3 4.6; do
  s=${c%%:*}; n=${c##*:}
  add "pushpay${n}_t$t|--cmd-vel $V 0 0 --duration 12 --push-force 250 --push-dur 0.1 --push-times $t --push-side left --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift $s"
  add "pushpay${n}_t${t}r|--cmd-vel $V 0 0 --duration 12 --push-force 250 --push-dur 0.1 --push-times $t --push-side right --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift $s"
done; done
run_case() {
  local spec="$1"; local n="${spec%%|*}"; local a="${spec#*|}"
  [ -f "$O/$n/metrics.json" ] && return 0
  # shellcheck disable=SC2086
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$n" --out "$O/$n" --heading-hold off --no-plot --no-timeseries $a > "$O/$n.log" 2>&1
}
for spec in "${CASES[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
  run_case "$spec" &
done
wait
"$PY" "$HERE/ps_suite_summary.py" "$O"
