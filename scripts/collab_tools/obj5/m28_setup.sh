#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, "m28" — port of the friend's WheelW method + the W-aware teacher fix,
# plans/obj5_m28_plan.md). From model_5500 (= the friend's ww1 @5500; resume, parent, anchor). patch_m28.py:
#   - W per env at reset: 50 % nominal 33-35, 50 % wide 26-40 (low end ramped 30 -> 26 over 100 updates);
#     every 2-6 s each env redraws W with probability 0.3 (XT_W8, XT_W8_RAMP, XT_W8_CHG);
#   - teacher rows (flat unloaded straight + climbing, as m26) labelled by m22 through the W-aware teacher with each
#     transition's recorded W (XT_W8_TEACH = mode,r0,r1,k from the laptop screen; XT_W8_BASE = m22 jit);
#   - everything else held to model_5500; turn rows f112 unless XT_W8_TURN=1; 400 updates.
# Usage: bash m28_setup.sh smoke|go "mode,r0,r1,k" [turn 0|1]
set -e
MODE=${1:-smoke}; TEACH=${2:?teacher mode,r0,r1,k}; TURN=${3:-0}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
# m26 sources = the .pre_m27 backups (taken before the m27 patch)
$PY $C/patch_m28.py $E.pre_m27 $E $B.pre_m27 $B
md5sum $E $B $E.pre_m27 $B.pre_m27
cd $R
mkdir -p checkpoints/x5500
[ -f checkpoints/x5500/model_5500.pt ] || cp $C/model_5500.pt checkpoints/x5500/model_5500.pt
md5sum checkpoints/x5500/model_5500.pt checkpoints/m22/model_5342_jit.pt
S=train/stages
sed -e 's#checkpoints/m25/model_5651.pt#checkpoints/x5500/model_5500.pt#g' \
    -e 's#^STAGE_RUN_NAME="m26"#STAGE_RUN_NAME="m28"#' -e 's#^export XT_D2_RUN="m26"#export XT_D2_RUN="m28"#' \
    -e 's#^export XT_W5_OUT=.*#export XT_W5_OUT=""#' \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/m22/model_5342_jit.pt"#' $S/m26.env > $S/m28.env
cat >> $S/m28.env <<EOF
# m28 (4 Dec, objective 5): from model_5500 (friend's ww1); friend's W recipe widened to 26-40 (+ mid-episode changes); W-aware m22 teacher $TEACH
export XT_W8="0.5,33.0,35.0,26.0,40.0"
export XT_W8_RAMP="100,30.0"
export XT_W8_CHG="0.3,2.0,6.0"
export XT_W8_TEACH="$TEACH"
export XT_W8_BASE="\${REPO}/checkpoints/m22/model_5342_jit.pt"
export XT_W8_TURN="$TURN"
EOF
diff $S/m26.env $S/m28.env || true
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m28"#STAGE_RUN_NAME="m28smk"#' $S/m28.env > $S/m28smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m28smk smoke > m28smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m28smoke.log
  tr '\r' '\n' < m28smoke.log | grep -a "full resume from\|w8_\|w5_W\|d2_frac_pteach\|d2_rmse_pteach\|Learning iteration\|Error\|Traceback" | tail -24
  tail -2 m28smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m28smk_smoke
else
  tmux new -d -s claude_m28 "PYTHON=$PY bash train/run_stage.sh m28 > m28.log 2>&1; echo TRAIN_EXIT \$? >> m28.log"
  echo launched
fi
