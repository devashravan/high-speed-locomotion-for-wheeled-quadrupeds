#!/usr/bin/env bash
# Mars side (1 Dec, plan m15 dash): screen PREBUILT packages (no build, no training), one batch, in this order:
#   1. obstacle group E, noise seeds 0-5 (egj.sh)                        -> speed/egj_<batch>.txt
#   2. 100 m dashes at 0 / 10 / 20 / 30 ms, 36 seeds (d1_meas_lat.py), dash posture (posture_audit F__lat0),
#      the team lead's motor eval at command 7 (run_hs.sh + over95_table.py)  -> speed/ps_<batch>.txt
#   3. pushes = groups D,G, noise seeds 0-2 (egj.sh)                     -> speed/egj_<batch>p.txt
# XT_DS_EXTRA="<label>=<pkg> ...": extra packages for step 2 only (the parent, for paired dash seeds).
# Usage: dsearch.sh <batch> <label>=<package dir name> [...]   (run under tmux claude_eg, XT_LEG_BRAKE=mirror exported)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/ps_$B.txt; : > $OUT
XT_SEEDS="0 1 2 3 4 5" bash tools/egj.sh $B "$@"
POL=""; LAB=""
for V in "$@" ${XT_DS_EXTRA:-}; do L=ps_${V%%=*}; J=$H/ckpt/${V#*=}/model_jit.pt; [ -f $J ] || { echo "PS_FAIL missing $J" >> $OUT; exit 1; }
  POL="$POL $L=$J"; LAB="$LAB $L"; done
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "PS_FAIL disk low" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
( n=0; for V in "$@" ${XT_DS_EXTRA:-}; do L=ps_${V%%=*}; rm -rf speed/hs_measured/$L speed/hs_measured/$L.log
    bash evalhs/run_hs.sh $L $H/ckpt/${V#*=}/model_jit.pt 7.0 & n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait; done; wait ) &
for L in $LAB; do rm -rf speed/d1/$L; done
XT_D1_KINDS=F XT_D1_NSEED=36 XT_D1_LATS="0 10 20 30" XT_JOBS=${XT_JOBS:-13} $PY -W ignore tools/d1_meas_lat.py speed/d1 $POL >> $OUT 2>&1
XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 $LAB >> $OUT 2>&1
for L in $LAB; do rm -rf speed/d1/$L; done
wait
$PY evalhs/over95_table.py speed/hs_measured $LAB >> $OUT 2>&1
for L in $LAB; do rm -rf speed/hs_measured/$L speed/hs_measured/$L.log; done
echo "PS_DONE $(date +%H:%M)" >> $OUT
XT_GROUP=D,G XT_SEEDS="0 1 2" bash tools/egj.sh ${B}p "$@"
df -Pm / | awk 'NR==2 {print $4 " MB free"}' >> $OUT
echo "DS_ALL_DONE $(date +%H:%M)" >> $OUT
