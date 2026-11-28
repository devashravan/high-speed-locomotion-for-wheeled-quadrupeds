#!/usr/bin/env bash
# Mars: measured-law watcher (Codex r34; the judge's new eval uses the measured dyno curve only).
# For every new checkpoint N (N % 50 == 0, N >= 50):
#  1. standing flat 100 m at cmd 6.0, seed 0, MEASURED law (primary) and linear law (logged only);
#     40-seed-per-law speed exam at 6.0 (needs 40 complete records per law, else retried; no streak update, no .done);
#  2. stop rules (training tmux session killed, reason logged), measured law only:
#     immediate: measured 100 m failed / incomplete or > 18.84 s, or measured exam median error > 0.40 m/s;
#     two consecutive checkpoints: measured 100 m > 18.34 s, or measured exam median error > 0.35 m/s;
#  3. payload gate open (TensorBoard full_ok) -> cap exam at the applied cap; cap file from the MEASURED pass count
#     (>= 36/40 -> +0.25, < 28/40 -> -0.25, bounds 6-8); gate closed -> cap held at 6.0;
#  4. every 150: 32-case suite on the measured law + linear battery (diagnostic).
# Usage: watch_meas.sh <run> <tmux_session>. Log: ~/claude_stab/speed/watch_<run>.txt.
# WM_EVERY / WM_MIN (default 50 / 50) or WM_LIST="50 74": which checkpoint labels are judged (rsl_rl labels are
# zero-based: model_74 holds 75 updates). WM_NOSTOP=1: report-only, a stop verdict is logged as WOULD STOP; end the
# watcher with `touch ~/claude_stab/STOP_watch_<run>`.
set -u
RUN="$1"; SESS="$2"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; CAPF="$HOME/claude_stab/cap_stab5.txt"
PY="$HOME/venvs/dhav/bin/python"
export PS_PY="$PY" PS_RITH="$HOME/claude_stab/rith" MUJOCO_GL=egl PYTHONUTF8=1
LOG="$S/watch_$RUN.txt"; touch "$LOG"
setcap() { [ "${WM_NOSTOP:-0}" = "1" ] && return 0; echo "$1" > "$CAPF.tmp" && mv "$CAPF.tmp" "$CAPF"; }   # report-only never writes the cap
[ -f "$CAPF" ] || setcap 6.0
PREV_SLOW=0; PREV_ERR=0
stop_run() { tmux kill-session -t "$SESS" 2>/dev/null; echo "$(date +%H:%M) $RUN STOPPED at $1: $2" >> "$LOG"; touch "$HOME/claude_stab/STOP_watch_$RUN"; }
dash() {  # <jit> <law> <out>  -> prints time or FAIL
  ( cd "$HOME/claude_stab/rith" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 "$PY" scripts/eval_scenario_dhav1w.py \
      --policy "$1" --name d --out "$3" --cmd-vel 6.0 0 0 --distance 100 --seed 0 --heading-hold off \
      --leg-curve "$2" --no-plot --no-timeseries > "$3.log" 2>&1 )
  "$PY" -c "
import json
try:
    m = json.load(open('$3/metrics.json'))['metrics']
    print(f\"{m['run_time_s']:.2f}\" if m.get('completed') and not m.get('fell') and not m.get('self_collision') else 'FAIL')
except Exception:
    print('FAIL')"
}
while [ ! -f "$HOME/claude_stab/STOP_watch_$RUN" ]; do
  R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for f in $(ls "$R"/model_*_jit.pt 2>/dev/null | sort -t_ -k2 -n); do
      N=$(basename "$f" | sed 's/model_\([0-9]*\)_jit.pt/\1/')
      if [ -n "${WM_LIST:-}" ]; then
        case " $WM_LIST " in *" $N "*) ;; *) continue ;; esac
      else
        [ "$N" -ge "${WM_MIN:-50}" ] && [ $((N % ${WM_EVERY:-50})) -eq 0 ] || continue
      fi
      [ -f "$S/chk_${RUN}_$N.done" ] && continue
      # 1. fixed-command checks
      DM=$(dash "$f" measured "$S/dashM_${RUN}_$N"); DL=$(dash "$f" linear "$S/dash_${RUN}_$N")
      EX=""; for attempt in 1 2; do
        EX=$(bash "$T/speed_exam.sh" "$f" "$S/exam6_${RUN}_$N" 6.0 14 2>/dev/null | tail -1)
        VL=$(echo "$EX" | awk '{print $4}'); VM=$(echo "$EX" | awk '{print $6}')
        [ "${VL:-0}" = "40" ] && [ "${VM:-0}" = "40" ] && break
      done
      if [ "${VL:-0}" != "40" ] || [ "${VM:-0}" != "40" ]; then
        echo "$(date +%H:%M) $RUN $N INCOMPLETE exam ($EX): retry next loop, no streak update" >> "$LOG"; continue
      fi
      PM=$(echo "$EX" | awk '{print $2}'); EM=$(echo "$EX" | awk '{print $10}')
      echo "$(date +%H:%M) $RUN $N SPEED 100m measured $DM s, linear $DL s (diag) | exam@6.0 $EX" >> "$LOG"
      touch "$S/chk_${RUN}_$N.done"
      # 2. stop rules (measured only)
      VERDICT=$("$PY" - "$DM" "${EM:-nan}" "$PREV_SLOW" "$PREV_ERR" <<'EOF'
import math, sys
d, em, ps, pe = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
try:
    em = float(em)
except ValueError:
    em = float("nan")
try:
    t = float(d)
except ValueError:
    t = float("nan")
# Codex r45: a non-finite time is a failure; the streak flags are printed for every verdict (no spaces inside)
slow = int(not math.isfinite(t) or t > 18.34); err = int(math.isfinite(em) and em > 0.35)
if not math.isfinite(t):
    print(f"STOP measured_100m_failed {slow} {err}")
elif t > 18.84:
    print(f"STOP measured_100m_{t}>18.84 {slow} {err}")
elif math.isnan(em):                    # Codex r35: fail closed when every measured exam trace was rejected
    print(f"STOP measured_exam_all_rejected {slow} {err}")
elif em > 0.40:
    print(f"STOP measured_exam_err_{em}>0.40 {slow} {err}")
elif (slow and ps) or (err and pe):
    print(f"STOP two_consecutive(slow={slow},{ps};err={err},{pe}) {slow} {err}")
else:
    print(f"OK - {slow} {err}")
EOF
)
      set -- $VERDICT
      PREV_SLOW=$3; PREV_ERR=$4
      if [ "$1" = "STOP" ]; then
        # WM_NOSTOP=1: report only (runs that are MEANT to change the gait may dip before they recover)
        if [ "${WM_NOSTOP:-0}" = "1" ]; then echo "$(date +%H:%M) $RUN $N WOULD STOP: $2 (report-only)" >> "$LOG"
        else stop_run "$N" "$2"; break; fi
      fi
      # 3. payload gate / cap exam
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
      f"{last('Curriculum/payload_severity/severity', float('nan')):.2f}", f"{last('Curriculum/terrain_levels/mean', float('nan')):.2f}")
EOF
)
      GATE=$(echo "$ST" | awk '{print $1}'); CAP=$(echo "$ST" | awk '{print $2}'); SEV=$(echo "$ST" | awk '{print $3}'); ROW=$(echo "$ST" | awk '{print $4}')
      if [ "$GATE" != "1" ]; then
        setcap 6.0
        echo "$(date +%H:%M) $RUN $N CAP gate closed (severity $SEV, row mean $ROW): cap held 6.0" >> "$LOG"
      else
        CX="$EX"
        if [ "$CAP" != "6.00" ]; then CX=$(bash "$T/speed_exam.sh" "$f" "$S/examcap_${RUN}_${N}_$CAP" "$CAP" 14 2>/dev/null | tail -1); fi
        NEW=$("$PY" - "$CAP" "$CX" <<'EOF'
import sys
c = float(sys.argv[1]); f = sys.argv[2].split()
try:
    pm, vm = int(f[1]), int(f[5])
except Exception:
    print(c); sys.exit()
if vm < 40:
    print(c)
elif pm >= 36:
    print(round(min(c + 0.25, 8.0), 2))
elif pm < 28:
    print(round(max(c - 0.25, 6.0), 2))
else:
    print(c)
EOF
)
        setcap "$NEW"
        echo "$(date +%H:%M) $RUN $N CAP gate OPEN (severity $SEV, row mean $ROW), applied $CAP: $CX -> cap file $NEW" >> "$LOG"
      fi
      # 4. suite (measured) + battery (linear, diagnostic) every 150
      if [ $((N % 150)) -eq 0 ]; then
        PS_LAW=measured bash "$T/ps_suite.sh" "$f" "$S/psM_${RUN}_$N" 6.0 12 > "$S/psM_${RUN}_$N.txt" 2>&1
        B=$(bash "$T/battery.sh" "$f" "$S/bat_${RUN}_$N" 6.0 14 2>/dev/null | tail -1)
        echo "$(date +%H:%M) $RUN $N SUITE(measured) $(grep GATE "$S/psM_${RUN}_$N.txt") | battery(linear) $B" >> "$LOG"
      fi
    done
  fi
  sleep 60
done
