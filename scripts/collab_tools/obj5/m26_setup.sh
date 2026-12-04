#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, "m26", team lead: "start m26 training on mars"). From m25 @5651 (resume, parent,
# anchor). Same teachers as m25 (g1 on teacher rows, f112 on turn rows), plus:
#   - teacher labels also on climbing rows (XT_W6_SLOPE_TEACH=1), at full copy weight (XT_D2_SLOPE_BCW=1.0); m25 lost
#     g1's slope gain because slopes copied plain m22;
#   - wheel limit 33-35 for 80 % of resets, 31.5 or 37.5 for 20 % (XT_W5_OUT), so the stride trigger cannot key on
#     33-35 alone (m25 collapsed to 5.45 m/s at W 31);
#   - 400 updates (m25's launch was still improving at the end).
# Usage: bash m26_setup.sh smoke | go
set -e
MODE=${1:-smoke}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
if [ ! -f $E.pre_m26 ]; then
  cp $E $E.pre_m26; cp $B $B.pre_m26
  $PY $C/patch_m26.py $E.pre_m26 $E $B.pre_m26 $B
fi
md5sum $E $B
cd $R
md5sum checkpoints/m25/model_5651.pt checkpoints/m25/model_5651_jit.pt
S=train/stages
sed -e 's#checkpoints/m22/model_5342.pt#checkpoints/m25/model_5651.pt#g' \
    -e 's#^STAGE_RUN_NAME="m25"#STAGE_RUN_NAME="m26"#' -e 's#^export XT_D2_RUN="m25"#export XT_D2_RUN="m26"#' \
    -e 's#^STAGE_ITERS=310#STAGE_ITERS=400#' -e 's#^export XT_D2_ITERS="310"#export XT_D2_ITERS="400"#' \
    -e 's#^export XT_D2_UPDATES="310"#export XT_D2_UPDATES="400"#' \
    -e 's#^export XT_W5_SCHED=.*#export XT_W5_SCHED="0:33:35,400:33:35"#' \
    -e 's#^export XT_D2_SLOPE_BCW=.*#export XT_D2_SLOPE_BCW="1.0"#' $S/m25.env > $S/m26.env
cat >> $S/m26.env <<'EOF'
# m26 (4 Dec, objective 5): from m25 @5651; teacher g1 also on climbing rows (full copy weight); wheel W 33-35 for 80 %, 31.5 / 37.5 for 20 % of resets; 400 updates
export XT_W6_SLOPE_TEACH="1"
export XT_W5_OUT="0.2,31.5,37.5"
EOF
diff $S/m25.env $S/m26.env || true
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m26"#STAGE_RUN_NAME="m26smk"#' $S/m26.env > $S/m26smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m26smk smoke > m26smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m26smoke.log
  tr '\r' '\n' < m26smoke.log | grep -a "m24 wheel\|posture teacher\|full resume from\|d2_frac_pteach\|d2_frac_slope\|w5_W\|Learning iteration\|Error\|Traceback" | tail -10
  tail -2 m26smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m26smk_smoke
else
  tmux new -d -s claude_m26 "PYTHON=$PY bash train/run_stage.sh m26 > m26.log 2>&1; echo TRAIN_EXIT \$? >> m26.log"
  echo launched
fi
