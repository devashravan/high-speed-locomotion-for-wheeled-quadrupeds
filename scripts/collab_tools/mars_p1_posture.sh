#!/usr/bin/env bash
# Mars side (28 Nov, the team lead: posture first): stance / pitch numbers of the given policies where they were not yet
# measured: launch and running posture at commands 3 / 5 / 7 (straight, from standing, 10 s) plain, with 30 ms action
# delay, with 10 kg centred and with 10 kg 7 cm forward; noise seeds 0-2, measured leg law, sensor noise on.
# Plus the standing reference of the same numbers. Table by tools/posture_audit.py.
# Usage: p1_posture.sh label=jit [label=jit ...]     Out: speed/p1_posture.txt   (tmux claude_p1)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
LOG=$H/speed/p1_posture.txt; : > $LOG
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "P1_FAIL disk low" >> $LOG; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
rm -rf speed/p1; mkdir -p speed/p1
$PY tools/stand_ref.py ckpt/pkg_e6_2000_c70/params/deploy.yaml >> $LOG 2>&1
J=speed/p1/jobs.txt; : > $J
for a in "$@"; do
  lab=${a%%=*}; jit=${a#*=}; [ -f "$jit" ] || { echo "P1_FAIL missing $jit" >> $LOG; exit 1; }
  for c in 3 5 7; do for s in 0 1 2; do
    echo "$lab $jit T__c${c} $s --cmd-vel $c 0 0" >> $J
    echo "$lab $jit T__c${c}_lat30 $s --cmd-vel $c 0 0 --latency-ms 30" >> $J
    echo "$lab $jit T__c${c}_pay10 $s --cmd-vel $c 0 0 --payload-kg 10 --com-shift 0 0 0" >> $J
    echo "$lab $jit T__c${c}_pay10x7 $s --cmd-vel $c 0 0 --payload-kg 10 --com-shift 0.07 0 0" >> $J
  done; done
done
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONUTF8=1
( cd rith && xargs -P 14 -L 1 bash $H/tools/p1_one.sh < $H/$J )
echo "runs with metrics: $(find speed/p1 -name metrics.json | wc -l) of $(wc -l < $J)" >> $LOG
$PY -W ignore tools/posture_audit.py speed/p1 >> $LOG 2>&1
find speed/p1 -name timeseries.npz -delete
df -Pm / | awk 'NR==2 {print $4 " MB free"}' >> $LOG
echo "P1_DONE $(date +%H:%M)" >> $LOG
