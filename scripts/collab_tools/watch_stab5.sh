#!/usr/bin/env bash
# Mars: Stab5 watcher (Codex r29 + r31 fixes). For every new checkpoint N (N % 50 == 0, N >= 100):
#  * reads the TRAINING's own state from TensorBoard: payload gate (Curriculum/payload_severity/full_ok) and the
#    applied forward cap (Curriculum/speed_levels/speed_cap_x);
#  * gate closed -> cap file held at 6.0, no exam;
#  * gate open -> external exam at the APPLIED cap; needs 40 valid records per law; both >= 36/40 -> +0.25,
#    either < 28/40 -> -0.25, bounds 6-8; atomic write; markers keyed by run / checkpoint / cap;
#  * every 150: the 32-case suite + battery (own marker, retried until it has a GATE line).
# Log: ~/claude_stab/speed/watch_stab5.txt. Stop: touch ~/claude_stab/STOP_watch_<run>.
set -u
RUN="${1:-stab5m}"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; CAPF="$HOME/claude_stab/cap_stab5.txt"
PY="$HOME/venvs/dhav/bin/python"
export PS_PY="$PY" PS_RITH="$HOME/claude_stab/rith" MUJOCO_GL=egl PYTHONUTF8=1
LOG="$S/watch_stab5.txt"; touch "$LOG"
setcap() { echo "$1" > "$CAPF.tmp" && mv "$CAPF.tmp" "$CAPF"; }
[ -f "$CAPF" ] || setcap 6.0
while [ ! -f "$HOME/claude_stab/STOP_watch_$RUN" ]; do
  R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for f in $(ls "$R"/model_*_jit.pt 2>/dev/null | sort -t_ -k2 -n); do
      N=$(basename "$f" | sed 's/model_\([0-9]*\)_jit.pt/\1/')
      [ "$N" -ge 100 ] && [ $((N % 50)) -eq 0 ] || continue
      ST=$("$PY" - "$R" "$N" <<'EOF'
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}); ea.Reload(); n = int(sys.argv[2])
def last(tag, default):
    try:
        v = [e.value for e in ea.Scalars(tag) if e.step <= n]
        return v[-1] if v else default
    except KeyError:
        return default
print(int(last("Curriculum/payload_severity/full_ok", 0.0) > 0.5), f"{last('Curriculum/speed_levels/speed_cap_x', 6.0):.2f}",
      f"{last('Curriculum/payload_severity/severity', float('nan')):.2f}")
EOF
)
      GATE=$(echo "$ST" | awk '{print $1}'); CAP=$(echo "$ST" | awk '{print $2}'); SEV=$(echo "$ST" | awk '{print $3}')
      KEY="${RUN}_${N}_cap${CAP}"
      if [ ! -f "$S/exam_$KEY.done" ]; then
        if [ "$GATE" != "1" ]; then
          setcap 6.0
          echo "$(date +%H:%M) $RUN $N EXAM skipped: payload gate closed (severity $SEV), cap held 6.0" >> "$LOG"
        else
          R1=$(bash "$T/speed_exam.sh" "$f" "$S/exam_$KEY" "$CAP" 14 2>/dev/null | tail -1)
          NEW=$("$PY" - "$CAP" "$R1" <<'EOF'
import sys
c = float(sys.argv[1]); f = sys.argv[2].split()
try:
    pl, pm, vl, vm = int(f[0]), int(f[1]), int(f[3]), int(f[5])
except Exception:
    print(c); sys.exit()
if vl < 40 or vm < 40:
    print(c)                                   # incomplete evidence: hold
elif pl >= 36 and pm >= 36:
    print(round(min(c + 0.25, 8.0), 2))
elif pl < 28 or pm < 28:
    print(round(max(c - 0.25, 6.0), 2))
else:
    print(c)
EOF
)
          setcap "$NEW"
          echo "$(date +%H:%M) $RUN $N EXAM gate open, severity $SEV, applied cap $CAP: $R1 -> cap file $NEW" >> "$LOG"
        fi
        touch "$S/exam_$KEY.done"
      fi
      if [ $((N % 150)) -eq 0 ] && ! grep -q GATE "$S/ps_${RUN}_$N.txt" 2>/dev/null; then
        bash "$T/ps_suite.sh" "$f" "$S/ps_${RUN}_$N" 6.0 12 > "$S/ps_${RUN}_$N.txt" 2>&1
        B=$(bash "$T/battery.sh" "$f" "$S/bat_${RUN}_$N" 6.0 14 2>/dev/null | tail -1)
        echo "$(date +%H:%M) $RUN $N SUITE $(grep GATE "$S/ps_${RUN}_$N.txt") | flat $(grep -E '^flat_lin ' "$S/ps_${RUN}_$N.txt" | awk '{print $7, $9}') | $B" >> "$LOG"
      fi
    done
  fi
  sleep 60
done
