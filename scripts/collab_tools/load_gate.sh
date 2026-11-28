#!/usr/bin/env bash
# Mars: Codex r35 load gate sweeps for one checkpoint, measured law, seeds 200-209, timeseries kept:
#   <out>/holes  = uneven 10 cm WITH potholes (default deck), 3.0-6.0 m/s (7 speeds)
#   <out>/bumps  = bumps only (--pothole-depth 0), 3.0 / 4.5 / 6.0
# Both load placements (centred, x+7; whole-robot COM z +0.14). Compare with load_gate.py <base> <cand>.
# Usage: load_gate.sh <jit> <out> [jobs=14]
set -u
P="$1"; O="$2"; J="${3:-14}"; T="$HOME/claude_stab/tools"
LSS_TS=1 bash "$T/load_speed_sweep.sh" "$P" "$O/holes" measured "$J" > "$O.holes.txt" 2>&1
LSS_TS=1 LSS_SPEEDS="3.0 4.5 6.0" LSS_EXTRA="--pothole-depth 0" bash "$T/load_speed_sweep.sh" "$P" "$O/bumps" measured "$J" > "$O.bumps.txt" 2>&1
echo "holes:"; cat "$O.holes.txt"; echo "bumps:"; cat "$O.bumps.txt"
