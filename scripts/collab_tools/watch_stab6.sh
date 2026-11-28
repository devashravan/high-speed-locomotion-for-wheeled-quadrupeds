#!/usr/bin/env bash
# Mars: Stab6 watcher (Codex rounds 29-32). For every new checkpoint N (N % 50 == 0, N >= 50):
#  1. fixed-command speed check: standing flat 100 m, linear law, cmd 6.0, seed 0 + the 40-seed-per-law exam AT 6.0;
#  2. Codex r32 stop rules (training tmux session killed, reason logged):
#     immediate: 100 m failed / incomplete or > 19.58 s, or linear exam median error > 0.40 m/s;
#     two consecutive checkpoints: 100 m > 19.08 s, or < 28/40 on the same law;
#  3. payload gate open (TensorBoard full_ok) -> cap exam at the APPLIED cap (6.0 reuses step 1), cap file update
#     (both >= 36/40 -> +0.25, either < 28/40 -> -0.25, bounds 6-8, 40 valid records per law required);
#     gate closed -> cap file held at 6.0;
#  4. every 150: 32-case suite + battery.
# Usage: watch_stab6.sh <run> <tmux_session>. Log: ~/claude_stab/speed/watch_<run>.txt.
set -u
RUN="$1"; SESS="$2"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; CAPF="$HOME/claude_stab/cap_stab5.txt"
PY="$HOME/venvs/dhav/bin/python"
export PS_PY="$PY" PS_RITH="$HOME/claude_stab/rith" MUJOCO_GL=egl PYTHONUTF8=1
LOG="$S/watch_$RUN.txt"; touch "$LOG"
setcap() { echo "$1" > "$CAPF.tmp" && mv "$CAPF.tmp" "$CAPF"; }
[ -f "$CAPF" ] || setcap 6.0
PREV_SLOW=0; PREV_LOWL=0; PREV_LOWM=0
stop_run() { tmux kill-session -t "$SESS" 2>/dev/null; echo "$(date +%H:%M) $RUN STOPPED at $1: $2" >> "$LOG"; touch "$HOME/claude_stab/STOP_watch_$RUN"; }
while [ ! -f "$HOME/claude_stab/STOP_watch_$RUN" ]; do
  R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for f in $(ls "$R"/model_*_jit.pt 2>/dev/null | sort -t_ -k2 -n); do
      N=$(basename "$f" | sed 's/model_\([0-9]*\)_jit.pt/\1/')
      [ "$N" -ge 50 ] && [ $((N % 50)) -eq 0 ] || continue
      [ -f "$S/chk_${RUN}_$N.done" ] && continue
      # 1. fixed-command speed check
      ( cd "$HOME/claude_stab/rith" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 "$PY" scripts/eval_scenario_dhav1w.py \
          --policy "$f" --name d --out "$S/dash_${RUN}_$N" --cmd-vel 6.0 0 0 --distance 100 --seed 0 --heading-hold off \
          --leg-curve linear --no-plot --no-timeseries > "$S/dash_${RUN}_$N.log" 2>&1 )
      D100=$("$PY" -c "
import json
try:
    m = json.load(open('$S/dash_${RUN}_$N/metrics.json'))['metrics']
    print(f\"{m['run_time_s']:.2f}\" if m.get('completed') and not m.get('fell') and not m.get('self_collision') else 'FAIL')
except Exception:
    print('FAIL')")
      EX=""; for attempt in 1 2; do
        EX=$(bash "$T/speed_exam.sh" "$f" "$S/exam6_${RUN}_$N" 6.0 14 2>/dev/null | tail -1)
        VL=$(echo "$EX" | awk '{print $4}'); VM=$(echo "$EX" | awk '{print $6}')
        [ "${VL:-0}" = "40" ] && [ "${VM:-0}" = "40" ] && break
      done
      PL=$(echo "$EX" | awk '{print $1}'); PM=$(echo "$EX" | awk '{print $2}'); EL=$(echo "$EX" | awk '{print $8}')
      echo "$(date +%H:%M) $RUN $N SPEED 100m $D100 s | exam@6.0 $EX" >> "$LOG"
      touch "$S/chk_${RUN}_$N.done"
      # 2. stop rules
      EM=$(echo "$EX" | awk '{print $10}')
      VERDICT=$("$PY" - "$D100" "${PL:-0}" "${PM:-0}" "${EL:-nan}" "$PREV_SLOW" "$PREV_LOWL" "$PREV_LOWM" "${EM:-nan}" <<'EOF'
import math, sys
d, pl, pm, el, ps, pll, plm = sys.argv[1:8]
pl, pm, ps, pll, plm = int(pl), int(pm), int(ps), int(pll), int(plm)
try:
    el = float(el)
except ValueError:
    el = float("nan")
if d == "FAIL":
    print("STOP 100m_failed 0 0 0"); sys.exit()
d = float(d)
if d > 19.58:
    print(f"STOP 100m_{d}>19.58 0 0 0"); sys.exit()
if not math.isnan(el) and el > 0.40:
    print(f"STOP linear_exam_err_{el}>0.40 0 0 0"); sys.exit()
# 14:36 change (told Codex r34): the pass COUNT flips 40 -> 1 for a 0.1 m/s drift near the 0.30 line, so the
# two-in-a-row speed rule uses the median error instead (> 0.35 m/s on the same law); hard stops unchanged.
try:
    em = float(sys.argv[8])
except (IndexError, ValueError):
    em = float("nan")
slow = int(d > 19.08); lowl = int(not math.isnan(el) and el > 0.35); lowm = int(not math.isnan(em) and em > 0.35)
if (slow and ps) or (lowl and pll) or (lowm and plm):
    print(f"STOP two_consecutive(slow={slow},{ps} lowlin={lowl},{pll} lowmeas={lowm},{plm}) 0 0 0"); sys.exit()
print(f"OK - {slow} {lowl} {lowm}")
EOF
)
      set -- $VERDICT
      if [ "$1" = "STOP" ]; then stop_run "$N" "$2"; break; fi
      PREV_SLOW=$3; PREV_LOWL=$4; PREV_LOWM=$5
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
    pl, pm, vl, vm = int(f[0]), int(f[1]), int(f[3]), int(f[5])
except Exception:
    print(c); sys.exit()
if vl < 40 or vm < 40:
    print(c)
elif pl >= 36 and pm >= 36:
    print(round(min(c + 0.25, 8.0), 2))
elif pl < 28 or pm < 28:
    print(round(max(c - 0.25, 6.0), 2))
else:
    print(c)
EOF
)
        setcap "$NEW"
        echo "$(date +%H:%M) $RUN $N CAP gate OPEN (severity $SEV, row mean $ROW), applied $CAP: $CX -> cap file $NEW" >> "$LOG"
      fi
      # 4. suite + battery every 150
      if [ $((N % 150)) -eq 0 ]; then
        bash "$T/ps_suite.sh" "$f" "$S/ps_${RUN}_$N" 6.0 12 > "$S/ps_${RUN}_$N.txt" 2>&1
        B=$(bash "$T/battery.sh" "$f" "$S/bat_${RUN}_$N" 6.0 14 2>/dev/null | tail -1)
        echo "$(date +%H:%M) $RUN $N SUITE $(grep GATE "$S/ps_${RUN}_$N.txt") | $B" >> "$LOG"
      fi
    done
  fi
  sleep 60
done
