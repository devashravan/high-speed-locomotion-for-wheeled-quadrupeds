#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, pure-RL arm "m24p"): install the m24 patch (options off by default), build the
# stage and run a smoke test. m24p = from m22 @5342 (parent, anchor and teacher = m22 itself), m22's env recipe, the
# wheel's actual max W lowered 40 -> 34 over updates 20-320, widened to 33-35 by update 400, held to 500; copy weight
# x0.1 on every row so PPO decides (the team lead's idea: let the policy find out that the legs must fill what the
# wheels cannot give). Usage: bash m24_setup.sh smoke | go
set -e
MODE=${1:-smoke}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
if [ ! -f $E.pre_m24 ]; then
  cp $E $E.pre_m24; cp $B $B.pre_m24
  $PY $C/patch_m24.py $E.pre_m24 $E $B.pre_m24 $B
fi
md5sum $E $B
cd $R
L=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m22 2>/dev/null | tail -1)
mkdir -p checkpoints/m22
if [ ! -f checkpoints/m22/model_5342.pt ]; then
  if [ -n "$L" ] && [ -f $L/model_5342.pt ]; then cp $L/model_5342.pt $L/model_5342_jit.pt checkpoints/m22/
  else cp ~/claude_stab/obj5/m22_ckpt/model_5342.pt ~/claude_stab/obj5/m22_ckpt/model_5342_jit.pt checkpoints/m22/; fi
fi
md5sum checkpoints/m22/model_5342.pt checkpoints/m22/model_5342_jit.pt
S=train/stages
sed -e 's#checkpoints/m20b/model_5033.pt#checkpoints/m22/model_5342.pt#g' \
    -e 's#^STAGE_RUN_NAME="m22"#STAGE_RUN_NAME="m24p"#' -e 's#^export XT_D2_RUN="m22"#export XT_D2_RUN="m24p"#' \
    -e 's#teachers/smoothc06_m20b_for_m22.pt#m22/model_5342_jit.pt#' \
    -e 's#^STAGE_ITERS=310#STAGE_ITERS=500#' -e 's#^export XT_D2_ITERS="310"#export XT_D2_ITERS="500"#' \
    -e 's#^export XT_D2_UPDATES="310"#export XT_D2_UPDATES="500"#' $S/m22.env > $S/m24p.env
cat >> $S/m24p.env <<'EOF'
# m24p (4 Dec, objective 5, pure-RL arm): from m22 @5342 (parent = anchor = teacher = m22); wheel actual max W 40 -> 34 over updates 20-320, 33-35 by 400, held to 500; copy weight x0.1 on every row
export XT_W5_SCHED="0:40:40,20:40:40,320:34:34,400:33:35,500:33:35"
export XT_W5_STEPS="48"
export XT_W5_EDGE="0.5"
export XT_W5_BCW="0.1"
EOF
diff $S/m22.env $S/m24p.env || true
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  # smoke variant: the wheel range starts moving at update 4, so the 13 smoke updates exercise the damping writes
  sed -e 's#^STAGE_RUN_NAME="m24p"#STAGE_RUN_NAME="m24psmk"#' $S/m24p.env > $S/m24psmk.env
  echo 'export XT_W5_SCHED="0:40:40,4:33:35"' >> $S/m24psmk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m24psmk smoke > m24psmoke.log 2>&1; echo "SMOKE_EXIT $?" >> m24psmoke.log
  tr '\r' '\n' < m24psmoke.log | grep -a "m24 wheel\|w5_\|b4_jit_frac\|Learning iteration\|Error\|error\|Traceback" | tail -16
  tail -3 m24psmoke.log
else
  tmux new -d -s claude_m24p "PYTHON=$PY bash train/run_stage.sh m24p > m24p.log 2>&1; echo TRAIN_EXIT \$? >> m24p.log"
  sleep 60; tr '\r' '\n' < m24p.log | grep -a "m24 wheel\|Learning iteration\|Traceback" | tail -4
fi
