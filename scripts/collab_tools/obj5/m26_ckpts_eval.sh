#!/usr/bin/env bash
# Mars (4 Dec ~03:55, team lead: "which of the m26 checkpoints is best?"): full zero5 battery (all cells, W 35 / 34 / 33,
# 12 seeds) on every saved m26 checkpoint not yet fully evaluated: 5700, 5800, 5900, 6000 (6050 = m26f, done).
set -u
H=$HOME/claude_stab; L=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_01-53-36_m26
PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > m26c_eval.log
for it in 5900 6000 5800 5700; do
  P=$H/ckpt/pkg_m26_$it; mkdir -p $P
  cp $L/model_${it}_jit.pt $P/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $P/
  $PY -W ignore zero5.py run m26_$it=$P 0-11 35,34,33 >> m26c_eval.log 2>&1
  echo "DONE $it $(date +%H:%M)" >> m26c_eval.log
done
echo M26C_EVAL_EXIT >> m26c_eval.log
df -Pm / | tail -1 >> m26c_eval.log
