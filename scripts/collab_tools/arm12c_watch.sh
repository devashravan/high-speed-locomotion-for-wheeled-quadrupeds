#!/usr/bin/env bash
# Mars: replay gates for the 500-update Arm 12 continuation. Pass the parent label used by arm12c_chain.sh.
# Every label: scripts/arm8_gate.py (100 m + 10 kg centred /
# forward-high on 10 cm uneven, seeds 0-4, measured law, 6.0, heading hold off, Stab2-250 params, 4 jobs), the launch line
# of the gate dash (peak nose-down in the first 2 s, time to 5 m/s), and the per-block training curves (arm10_curves.py).
# Stab2-250 once with the same harness first. Log: ~/claude_stab/speed/arm12c_gate.txt (mirrored to collab/live/gates)
set -u
if [[ $# != 1 || ! $1 =~ ^[0-9]{1,3}$ ]]; then
  echo "Usage: $0 <selected Arm 12 checkpoint label>" >&2
  exit 2
fi
parent=$((10#$1))
first=$(( (parent / 50 + 1) * 50 ))
last=$(( parent + 500 ))
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm12c_gate.txt; touch $LOG
cd $H
if [ ! -d $S/a10g_stab2_250 ]; then
  { echo "=== $(date +%H:%M) Stab2-250 (reference, same harness)"
    $PY scripts/arm8_gate.py $H/ckpt/pkg_stab2_250_cap6/model_250_jit.pt $S/a10g_stab2_250 --payload-adaptive --jobs 4
    $PY tools/launch_line.py $S/a10g_stab2_250/dash; } >> $LOG 2>&1
fi
for N in $(seq "$first" 50 "$last"); do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm12c 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm12c exit" $H/arm12c.log 2>/dev/null; then echo "A12C_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  { echo "=== $(date +%H:%M) arm12c label $N"
    $PY scripts/arm8_gate.py $R/model_${N}_jit.pt $S/a10g_arm12c_$N --payload-adaptive --jobs 4
    $PY tools/launch_line.py $S/a10g_arm12c_$N/dash
    $PY tools/arm10_curves.py $R $N; } >> $LOG 2>&1
done
echo A12C_DONE >> $LOG
