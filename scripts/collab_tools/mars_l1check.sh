#!/usr/bin/env bash
# Mars side (1 Dec): development check of launch-run L1 checkpoints (and m14 as the paired parent), NO training.
# Per label: 100 m dashes 12 seeds at 0 / 10 / 20 ms + dash posture (speed/ps_<batch>.txt), then group E (obstacles:
# uneven 4 / 8, blocks 10, bars, step, mixed; bars / step reported only) x seeds 0 1, group C (10 kg payload) x seed 0,
# group D (pushes) x seed 0 (speed/egj_<batch>*.txt). One batch at a time; run in tmux claude_eg with XT_LEG_BRAKE=mirror.
# Usage: l1check.sh <batch> <label>=<package dir> [...]
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/ps_$B.txt; : > $OUT
POL=""; LAB=""
for V in "$@"; do L=ps_${V%%=*}; J=$H/ckpt/${V#*=}/model_jit.pt; [ -f $J ] || { echo "PS_FAIL missing $J" >> $OUT; exit 1; }
  POL="$POL $L=$J"; LAB="$LAB $L"; done
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "PS_FAIL disk low" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
for L in $LAB; do rm -rf speed/d1/$L; done
XT_D1_KINDS=F XT_D1_NSEED=${XT_NSEED:-12} XT_D1_LATS="0 10 20" XT_JOBS=${XT_JOBS:-14} $PY -W ignore tools/d1_meas_lat.py speed/d1 $POL >> $OUT 2>&1
XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 $LAB >> $OUT 2>&1
for L in $LAB; do rm -rf speed/d1/$L; done
echo "PS_DONE $(date +%H:%M)" >> $OUT
XT_SEEDS="${XT_ESEEDS:-0 1}" bash tools/egj.sh ${B}e "$@"
XT_GROUP=C XT_SEEDS="${XT_CSEEDS:-0}" bash tools/egj.sh ${B}c "$@"
XT_GROUP=D XT_SEEDS="${XT_DSEEDS:-0}" bash tools/egj.sh ${B}d "$@"
df -Pm / | awk 'NR==2 {print $4 " MB free"}' >> $OUT
echo "L1C_DONE $(date +%H:%M)" >> $OUT
