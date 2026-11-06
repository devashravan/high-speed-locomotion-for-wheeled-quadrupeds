#!/usr/bin/env bash
# Copy the final Phase5 (and Phase4 fine-tune) checkpoints from mars to this Mac
# for evaluation. One SSH connection, so the password is asked once.
#
#   scripts/fetch_phase5_runs.sh                 # -> ~/Desktop/p5_eval/<run>/
#   DEST=~/somewhere scripts/fetch_phase5_runs.sh
#   REMOTE=mars@10.61.0.192 scripts/fetch_phase5_runs.sh
#
# For the newest run folder of each kind (p5_teacher, p5_student, p5_student_ft,
# p4_student_ft) it copies the highest-numbered model_N.pt, its model_N_jit.pt
# and params/ (deploy.yaml, env/agent cfg), keeping the <run>/ layout so the
# eval scripts find params/deploy.yaml next to the policy.
set -euo pipefail

REMOTE="${REMOTE:-mars@10.61.0.192}"
LOGS="${LOGS:-/home/mars/manit_interiit/high-speed-locomotion-for-wheeled-quadrupeds/logs/him_rsl_rl/mjlab/dhav1w/highspeed}"
DEST="${DEST:-$HOME/Desktop/p5_eval}"
KINDS="${KINDS:-p5_teacher p5_student p5_student_ft p4_student_ft}"

mkdir -p "$DEST"
echo "[fetch] $REMOTE:$LOGS -> $DEST"

# Remote side: list the files to send, then stream them as one tar.
ssh "$REMOTE" "LOGS='$LOGS' KINDS='$KINDS' bash -s" <<'REMOTE_EOF' | tar xzf - -C "$DEST"
set -e
cd "$LOGS"
files=()
for k in $KINDS; do
  run=$(ls -td -- *_"$k" 2>/dev/null | head -1 || true)
  [ -n "$run" ] || { echo "[fetch] no run for $k" >&2; continue; }
  m=$(ls "$run"/model_*.pt 2>/dev/null | grep -v '_jit\.pt$' | sort -V | tail -1 || true)
  [ -n "$m" ] || { echo "[fetch] no checkpoint in $run" >&2; continue; }
  echo "[fetch] $k: $m" >&2
  files+=("$m")
  [ -f "${m%.pt}_jit.pt" ] && files+=("${m%.pt}_jit.pt")
  [ -d "$run/params" ] && files+=("$run/params")
done
tar czf - "${files[@]}"
REMOTE_EOF

echo "[fetch] done:"
find "$DEST" -name "*.pt" -o -name deploy.yaml | sort | sed 's/^/  /'
