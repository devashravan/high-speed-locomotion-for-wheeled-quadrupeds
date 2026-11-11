#!/usr/bin/env bash
# Evaluate every 100th checkpoint of a run, each new one once:
#   1. leaderboard proxy v3 (gate, velocity ladder to SPEED, stress, MC worlds,
#      randomised dash series; fall forensics in falls.md) + stall guard
#   2. gait gate (stride_diag: dash, 10 cm rough strip at 5 m/s, 10 kg dash)
#   3. 100 m flat   4. 100 m 10 cm uneven   5. 100 m 10 cm random blocks
#   6. 100 m grass-like: 3 cm bumps, friction 0.6, rolling 0.02 m, soft contact
#      (solref 0.035 s), motors x0.9 (all beyond the training DR on purpose)
# and appends one VERDICT line per checkpoint (stability / stall / gait gate /
# ladder / dash-series odds / real-run readiness) to analysis/progress_<tag>.txt.
# Re-running skips checkpoints already evaluated. WATCH=1 keeps polling.
#
# On the PC (WSL, env pizza): pulls checkpoints from the cluster over ssh/scp.
#   scripts/watch_eval_checkpoints.sh <remote run dir> <tag> [every=100] [start=100]
#   WATCH=1 INTERVAL=900 scripts/watch_eval_checkpoints.sh ~/rith-hsl/logs/.../phase3/<TS> gait_sprint2
# On the cluster itself (env dhav): HOST=local reads the run dir directly.
#   HOST=local WATCH=1 WORKERS=8 scripts/watch_eval_checkpoints.sh logs/.../phase3/<TS> gait_sprint5
#
# Knobs (environment): SPEED (RC full throttle and ladder top, default 7.0),
# WORKERS (proxy processes, default 1), MC (Monte-Carlo worlds, default 16),
# SERIES (randomised 100 m dashes, default 12), QUICK=1 (reduced proxy suite),
# COURSE_SEEDS (seeded repeats of each course, default 1), GRASS_ARGS,
# SKIP_COURSES=1 / SKIP_GAIT=1 to save time.
#
# Set up an SSH key once so scp does not ask for the password every time:
#   ssh-keygen -t ed25519   (Enter x3)  &&  ssh-copy-id vineet51005@192.168.104.73
set -uo pipefail

REMOTE_RUN="${1:?remote run dir, e.g. ~/rith-hsl/logs/him_rsl_rl/mjlab/dhav1w/<exp>/phase3/<TS>}"
TAG="${2:?tag, e.g. gait_sprint5}"
EVERY="${3:-100}"
START="${4:-100}"
HOST="${HOST:-vineet51005@192.168.104.73}"
SPEED="${SPEED:-7.0}"
WORKERS="${WORKERS:-1}"
MC="${MC:-16}"
SERIES="${SERIES:-12}"
COURSE_SEEDS="${COURSE_SEEDS:-1}"
QUICK_FLAG=""
[[ -n "${QUICK:-}" ]] && QUICK_FLAG="--quick"
GRASS_ARGS="${GRASS_ARGS:---ground-friction 0.6 --ground-rolling 0.02 --ground-timeconst 0.035 --motor-scale 0.9}"
if [[ "$HOST" == "local" ]]; then
  LOCAL="$REMOTE_RUN"            # checkpoints and params/ are already here
else
  LOCAL="logs/cluster_trot/$TAG"
fi
PROGRESS="analysis/progress_$TAG.txt"
mkdir -p "$LOCAL" analysis

verdict() {   # one line from the proxy's results.json + the stall guard + the gait gate
  python - "$1" "$2" "$3" "$4" <<'PY'
import json, sys
lb, stall, diag, n = sys.argv[1:5]
try:
    r = json.load(open(f"{lb}/results.json", encoding="utf-8"))["score"]
except Exception as e:  # noqa: BLE001
    print(f"VERDICT model_{n}: proxy results missing ({e})"); sys.exit()
st = "PASS" if r["leaderboard"]["stability_met"] else "FAIL"
try:
    sg = "PASS" if "RESULT: PASS" in open(stall, encoding="utf-8").read() else "FAIL"
except OSError:
    sg = "-"
try:
    gg = "PASS" if json.load(open(f"{diag}/diag.json", encoding="utf-8"))["gait_gate"]["pass"] else "FAIL"
except Exception:  # noqa: BLE001
    gg = "-"
lad = r.get("ladder", {}).get("nominal") or {}
fld = r.get("ladder", {}).get("field") or {}
ser = r.get("series", {})
top = r["leaderboard"].get("top_speed_mps")
print(f"VERDICT model_{n}: top {top if top is None else round(top, 2)} m/s | stability {st} "
      f"({r['leaderboard']['gate_passed']}) | stall {sg} | gait gate {gg} | ladder stable "
      f"{lad.get('stable_up_to')} clean {lad.get('clean_up_to')} | field ladder stable {fld.get('stable_up_to')} | "
      f"series {ser.get('ok')}/{ser.get('n')} | ready {'yes' if r['readiness']['ready'] else 'no'} | "
      f"falls {len(r.get('falls', []))}")
for f in r.get("falls", [])[:4]:
    print(f"  FALL {f['scenario']}: {f['narrative']}")
PY
}

eval_one() {
  local N="$1" M="$LOCAL/model_${N}_jit.pt" LB="analysis/leaderboard/${TAG}__model_${N}_jit"
  local DIAG="analysis/stride_diag/${TAG}_${N}"
  echo "================ $TAG model_$N ================"
  python scripts/leaderboard_eval_dhav1w.py --policy "$M" --label "${TAG}/model_${N}_jit" \
    --vmax "$SPEED" --workers "$WORKERS" --mc "$MC" --series "$SERIES" $QUICK_FLAG || return 1
  python scripts/stall_guard.py "$LB" --quiet | tee "$LB/stall_guard.txt"
  if [[ -z "${SKIP_GAIT:-}" ]]; then
    python scripts/stride_diag_dhav1w.py --policy "$M" --label "${TAG}_${N}" --vmax "$SPEED" \
      --only dash uneven_v5 dash_pl10 > "$LB/stride_diag.txt" 2>&1 || echo "[watch] stride_diag failed"
  fi
  if [[ -z "${SKIP_COURSES:-}" ]]; then
    SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_flat" scripts/eval_course_dhav1w.sh "$M" \
      --sections start finish --finish-len 100 --seeds 1 > /dev/null
    SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_uneven" scripts/eval_course_dhav1w.sh "$M" \
      --sections start uneven finish --uneven-len 100 --uneven-height 0.10 --finish-len 4 \
      --seeds "$COURSE_SEEDS" > /dev/null
    SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_blocks" scripts/eval_course_dhav1w.sh "$M" \
      --sections start blocks finish --blocks-len 100 --block-height 0.10 0.10 --finish-len 4 \
      --seeds "$COURSE_SEEDS" > /dev/null
    # shellcheck disable=SC2086
    SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_grass" scripts/eval_course_dhav1w.sh "$M" \
      --sections start uneven finish --uneven-len 100 --uneven-height 0.03 --finish-len 4 \
      --seeds "$COURSE_SEEDS" $GRASS_ARGS > /dev/null
  fi
  {
    echo "================ $TAG model_$N ================"
    grep -m1 "top speed" "$LB/scorecard.md" | sed 's/\*//g'
    verdict "$LB" "$LB/stall_guard.txt" "$DIAG" "$N"
    grep -E "RESULT|STALL|FELL|DNF|NOSTOP|GATE|joint margin" "$LB/stall_guard.txt"
    [[ -f "$LB/stride_diag.txt" ]] && grep -E "gait gate|FAIL " "$LB/stride_diag.txt"
    if [[ -z "${SKIP_COURSES:-}" ]]; then
      python scripts/course_summary.py --brief "analysis/course100/${TAG}_${N}_flat" \
        "analysis/course100/${TAG}_${N}_uneven" "analysis/course100/${TAG}_${N}_blocks" \
        "analysis/course100/${TAG}_${N}_grass"
    fi
    echo
  } | tee -a "$PROGRESS"
}

while true; do
  # params/ (deploy.yaml, agent.yaml) once: the proxy needs them next to the checkpoints
  if [[ "$HOST" == "local" ]]; then
    mapfile -t AVAIL < <(ls "$REMOTE_RUN" 2>/dev/null \
      | sed -n 's/^model_\([0-9]\+\)_jit\.pt$/\1/p' | sort -n)
  else
    [[ -f "$LOCAL/params/deploy.yaml" ]] || scp -q -r "$HOST:$REMOTE_RUN/params" "$LOCAL/"
    mapfile -t AVAIL < <(ssh "$HOST" "ls $REMOTE_RUN" 2>/dev/null \
      | sed -n 's/^model_\([0-9]\+\)_jit\.pt$/\1/p' | sort -n)
  fi
  for N in "${AVAIL[@]}"; do
    (( N >= START && N % EVERY == 0 )) || continue
    [[ -f "analysis/leaderboard/${TAG}__model_${N}_jit/stall_guard.txt" ]] && continue
    [[ -f "$LOCAL/model_${N}_jit.pt" ]] || scp -q "$HOST:$REMOTE_RUN/model_${N}_jit.pt" "$LOCAL/" || continue
    eval_one "$N" || echo "[watch] model_$N: proxy failed, skipped"
  done
  [[ -n "${WATCH:-}" ]] || break
  echo "[watch] $(date +%H:%M) waiting ${INTERVAL:-900} s for new checkpoints ..."
  sleep "${INTERVAL:-900}"
done
echo "[watch] summary of every checkpoint: $PROGRESS"
