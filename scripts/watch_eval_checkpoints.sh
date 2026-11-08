#!/usr/bin/env bash
# Pull every 100th checkpoint of a cluster run and evaluate each new one:
#   1. leaderboard proxy (+ stall guard)
#   2. 100 m flat   3. 100 m 10 cm uneven   4. 100 m 10 cm random blocks
# Run in WSL (conda env pizza) from the repo root. Re-running skips checkpoints
# already evaluated. WATCH=1 keeps polling the cluster.
#
#   scripts/watch_eval_checkpoints.sh <remote run dir> <tag> [every=100] [start=100]
#   WATCH=1 INTERVAL=900 scripts/watch_eval_checkpoints.sh ~/rith-hsl/logs/.../phase3/<TS> gait_sprint2
#
# Set up an SSH key once so scp does not ask for the password every time:
#   ssh-keygen -t ed25519   (Enter x3)  &&  ssh-copy-id vineet51005@192.168.104.73
set -uo pipefail

REMOTE_RUN="${1:?remote run dir, e.g. ~/rith-hsl/logs/him_rsl_rl/mjlab/dhav1w/<exp>/phase3/<TS>}"
TAG="${2:?tag, e.g. gait_sprint2}"
EVERY="${3:-100}"
START="${4:-100}"
HOST="${HOST:-vineet51005@192.168.104.73}"
SPEED="${SPEED:-5.5}"
LOCAL="logs/cluster_trot/$TAG"
PROGRESS="analysis/progress_$TAG.txt"
mkdir -p "$LOCAL" analysis

eval_one() {
  local N="$1" M="$LOCAL/model_${N}_jit.pt" LB="analysis/leaderboard/${TAG}__model_${N}_jit"
  echo "================ $TAG model_$N ================"
  python scripts/leaderboard_eval_dhav1w.py --policy "$M" --vmax "$SPEED" --workers 1 --mc 8 || return 1
  python scripts/stall_guard.py "$LB" | tee "$LB/stall_guard.txt"
  SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_flat" scripts/eval_course_dhav1w.sh "$M" \
    --sections start finish --finish-len 100 > /dev/null
  SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_uneven" scripts/eval_course_dhav1w.sh "$M" \
    --sections start uneven finish --uneven-len 100 --uneven-height 0.10 --finish-len 4 > /dev/null
  SPEEDS="$SPEED" OUT="analysis/course100/${TAG}_${N}_blocks" scripts/eval_course_dhav1w.sh "$M" \
    --sections start blocks finish --blocks-len 100 --block-height 0.10 0.10 --finish-len 4 > /dev/null
  {
    echo "================ $TAG model_$N ================"
    grep -m1 "top speed" "$LB/scorecard.md" | sed 's/\*//g'
    grep -E "RESULT|STALL|joint margin" "$LB/stall_guard.txt"
    python scripts/course_summary.py "analysis/course100/${TAG}_${N}_flat" \
      "analysis/course100/${TAG}_${N}_uneven" "analysis/course100/${TAG}_${N}_blocks"
    echo
  } | tee -a "$PROGRESS"
}

while true; do
  # params/ (deploy.yaml, agent.yaml) once: the proxy needs them next to the checkpoints
  [[ -f "$LOCAL/params/deploy.yaml" ]] || scp -q -r "$HOST:$REMOTE_RUN/params" "$LOCAL/"
  mapfile -t AVAIL < <(ssh "$HOST" "ls $REMOTE_RUN" 2>/dev/null \
    | sed -n 's/^model_\([0-9]\+\)_jit\.pt$/\1/p' | sort -n)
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
