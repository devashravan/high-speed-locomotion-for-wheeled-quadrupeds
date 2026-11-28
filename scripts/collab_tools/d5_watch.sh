#!/usr/bin/env bash
# Screens for an Objective D2 run, on Mars. The references b1d_1076 and a1e_919 are always included (their runs are
# cached under speed/d1, speed/d2; a student label carries the run directory's timestamp, so a rerun never reuses
# another run's results - Codex 143).
#   d5_watch.sh dash <run>                 12-seed dashes at 0 / 30 ms for EVERY saved checkpoint  -> speed/d5_<run>_dash.txt
#   d5_watch.sh full <run> <ckpt> [...]    the whole D screen for the named checkpoints: d1_meas (turns, lateral, tracking,
#                                          floors), d2_delay (10 / 20 / 30 ms), d3_sweep (speed sweep -1 ... 7 at all four
#                                          delays, hard turns at 0 and 30 ms, turn posture), posture audit
#                                                                                    -> speed/d5_<run>_full.txt
set -u
MODE=${1:?mode}; RN=${2:?run}; shift 2
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/d5_${RN}_$MODE.txt; : > $OUT
fail() { echo "D5_WATCH_FAIL $*" >> $OUT; exit 1; }
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1); [ -n "$R" ] || fail "no run dir"
STAMP=$(basename "$R" | cut -c12-19 | tr -d -)          # HHMMSS of the run directory
BASE=$C/pkg_b1d_1076_c70
REF="b1d_1076=$BASE/model_jit.pt a1e_919=$C/pkg_a1e_919_c70/model_jit.pt"
pkg() {  # <ckpt> -> echoes label=jit
  local M=$1 J=$R/model_${1}_jit.pt P=$C/pkg_$(basename "$R")_${1}_c70
  [ -f "$J" ] || fail "checkpoint $M not exported"
  mkdir -p $P; cp $J $P/model_jit.pt || fail "copy"; rm -rf $P/params; cp -r $BASE/params $P/ || fail "params"
  echo "${RN}${STAMP}_$M=$P/model_jit.pt"
}
echo "run dir $R" >> $OUT
# never stack evaluator batches (Mars ran out of RAM on 27 Nov): wait for any other screen to finish first
while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done
if [ "$MODE" = dash ]; then
  POL="$REF"
  for M in $(ls $R/model_*_jit.pt | sed -n "s/^.*model_\([0-9]*\)_jit\.pt$/\1/p" | sort -n); do POL="$POL $(pkg $M)"; done
  XT_D1_KINDS=F XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 $POL >> $OUT 2>&1 || fail "dashes"
else
  [ $# -gt 0 ] || fail "no checkpoints named"
  POL="$REF"; for M in "$@"; do POL="$POL $(pkg $M)"; done
  echo "policies: $POL" >> $OUT
  echo "=== $(date +%H:%M) d1_meas" >> $OUT
  XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 $POL >> $OUT 2>&1 || fail "d1_meas"
  echo "=== $(date +%H:%M) d2_delay" >> $OUT
  XT_JOBS=16 $PY -W ignore tools/d2_delay.py speed/d2 $POL >> $OUT 2>&1 || fail "d2_delay"
  echo "=== $(date +%H:%M) d3_sweep" >> $OUT
  XT_D3_LAGS=0,10,20,30 XT_D3_ZLAGS=0,30 XT_JOBS=16 $PY -W ignore tools/d3_sweep.py speed/d1 $POL >> $OUT 2>&1 || fail "d3_sweep"
  echo "=== $(date +%H:%M) posture, straight tracking runs and the 0 ms dashes" >> $OUT
  XT_PA_CASE=T__,F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 >> $OUT 2>&1 || fail "posture"
fi
grep -q "FAILED\|failed to read [1-9]" $OUT && echo "D5_WATCH_INCOMPLETE (see FAILED lines)" >> $OUT
find speed/d1 -name "*.log" -size -300k -delete
df -h / | tail -1 >> $OUT
echo "D5_WATCH_DONE $(date +%H:%M)" >> $OUT
