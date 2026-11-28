#!/usr/bin/env bash
# Mars side (28 Nov): posture of trained packages over a list of forward commands (straight, from standing, 10 s,
# 3 noise seeds, measured leg law, sensor noise on) -> tools/posture_audit.py table.
# Usage: cposture.sh <batch> <label>=<package dir name> [...]     XT_MS_CMDS="1 2 3 3.5 4 4.5 5"   Out: speed/cp_<batch>.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/cp_$B.txt; : > $OUT
while tmux has-session -t =claude_ps 2>/dev/null || tmux has-session -t =claude_d12 2>/dev/null || pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 10; done
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "CP_FAIL disk low" >> $OUT; exit 1; }
rm -rf speed/cp; mkdir -p speed/cp; J=speed/cp/jobs.txt; : > $J
for V in "$@"; do
  L=${V%%=*}; P=$H/ckpt/${V#*=}/model_jit.pt; [ -f "$P" ] || { echo "CP_FAIL missing $P" >> $OUT; exit 1; }
  for c in ${XT_MS_CMDS:-1 2 3 3.5 4 4.5 5}; do for s in 0 1 2; do echo "$L $P T__c$c $s --cmd-vel $c 0 0" >> $J; done; done
done
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONUTF8=1 P1_DIR=speed/cp
( cd rith && xargs -P 14 -L 1 bash $H/tools/p1_one.sh < $H/$J )
echo "runs with metrics: $(find speed/cp -name metrics.json | wc -l) of $(wc -l < $J)" >> $OUT
$PY -W ignore tools/posture_audit.py speed/cp >> $OUT 2>&1
rm -rf speed/cp
echo "CP_DONE $(date +%H:%M)" >> $OUT
