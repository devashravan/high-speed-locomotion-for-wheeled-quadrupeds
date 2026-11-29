#!/usr/bin/env bash
# PS-faithful stability suite (teammate A's eval_scenario_dhav1w.py, CPU), one policy.
# Usage: ps_suite.sh <policy_jit.pt> <out_dir> [V=6.0] [jobs=4]
# PS envelope (README "Operating envelope"): payload >=10 kg ON TOP, whole-robot COM shift +-7 cm x/y,
# +14 cm z (judge 14 Nov: whole robot); lateral push 250 N x 0.1 s; obstacles to ~10 cm, uneven
# terrain; 70 deg tilt = fall. Any fall or self-collision in any case = fail (POC 10 Nov).
# --com-shift is the WHOLE-robot shift; the evaluator places the 10 kg box at c0 + shift*(M+m)/m,
# so z +0.14 puts it ~0.46 m above the robot COM, i.e. on top of the trunk.
set -u
P="$1"; O="$2"; V="${3:-6.0}"; J="${4:-4}"; mkdir -p "$O"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PS_PY:-/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe}"
cd "${PS_RITH:-/d/inter iit/rith-run-readonly}"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V6=$("$PY" -c "print(round(0.6*$V, 2))")
CASES=()
add() { CASES+=("$*"); }
# name | args
add "flat_lin|--cmd-vel $V 0 0 --distance 100 --leg-curve ${PS_LAW:-linear}"
add "flat_meas|--cmd-vel $V 0 0 --distance 100 --leg-curve measured"
add "flat_mu05|--cmd-vel $V 0 0 --distance 100 --leg-curve ${PS_LAW:-linear} --friction 0.5"
for xyz in "0 0 0.14" "0.07 0 0.14" "-0.07 0 0.14" "0 0.07 0.14" "0 -0.07 0.14" "0.07 0.07 0.14" "0.07 -0.07 0.14" "-0.07 0.07 0.14" "-0.07 -0.07 0.14"; do
  t=$(echo "$xyz" | awk '{printf "x%+d_y%+d", $1*100, $2*100}')
  add "pay_flat_$t|--cmd-vel $V 0 0 --distance 100 --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift $xyz"
done
for s in 0 1 2 3 4; do
  add "uneven_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --seed $s"
  add "blocks_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain blocks --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --seed $s"
done
for s in 0 1 2; do
  add "blocks_slow_s$s|--cmd-vel $V6 0 0 --distance 60 --runup 20 --terrain blocks --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --seed $s"
  add "pay_uneven_s$s|--cmd-vel $V 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift 0.07 0.07 0.14 --seed $s"
done
add "push_s0|--cmd-vel $V 0 0 --duration 14 --push-force 250 --push-dur 0.1 --push-times 4 9 --push-side alternate --leg-curve ${PS_LAW:-linear} --seed 0"
add "push_rev|--cmd-vel $V 0 0 --duration 14 --push-force 250 --push-dur 0.1 --push-times 5 10 --push-side right --leg-curve ${PS_LAW:-linear} --seed 0"
add "push_pay|--cmd-vel $V 0 0 --duration 14 --push-force 250 --push-dur 0.1 --push-times 4 9 --push-side alternate --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift 0.07 0.07 0.14"
add "push_pay_slow|--cmd-vel 2.0 0 0 --duration 14 --push-force 250 --push-dur 0.1 --push-times 4 9 --push-side alternate --leg-curve ${PS_LAW:-linear} --payload-kg 10 --com-shift -0.07 -0.07 0.14"

SCREEN_RE="^(flat_lin|flat_meas|pay_flat_x\+0_y\+0|pay_flat_x\+7_y\+0|pay_flat_x\+7_y-7|pay_flat_x\+0_y\+7|pay_flat_x-7_y-7|uneven_s[012]|blocks_s[012]|push_pay)$"
run_case() {
  local spec="$1"; local n="${spec%%|*}"; local a="${spec#*|}"
  if [ -n "${PS_SCREEN:-}" ] && ! [[ "$n" =~ $SCREEN_RE ]]; then return 0; fi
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
