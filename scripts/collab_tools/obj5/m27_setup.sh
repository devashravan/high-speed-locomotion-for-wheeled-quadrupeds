#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, "m27", team lead: "fix this acceleration ... if the command is 7 i have to stride
# ASAP", then "Yes, set up m27"). From m26 @6000 (best m26 checkpoint: 5 failures of 468, fastest; resume, parent,
# anchor). Same teachers as m26 (g1 on flat / climbing straight rows, f112 on turn rows), plus (patch_m27.py):
#   - LAUNCH LANE: 50 % of fresh flat unloaded plain rows stand 0.5-1.5 s at zero command, then a straight step to
#     5.5-7.5 m/s (XT_M27_L); in the first 2.0 s after the step: progress reward + clip(vx / cmd, 0, 1) (weight 1.0),
#     pitch cost beyond +-3 deg (weight 1.0), launch height floor 0.40 m (weight 0.5); copy weight 0 on those rows
#     (XT_M27_LBCW=0) so PPO, not the g1 copy, decides how the launch goes;
#   - wheel limit: 25 % of resets uniform 26-33 rad/s (m26 drops to rolling only below W 30), 10 % at 37.5, the rest
#     33-35 (XT_W7_MIX; m26's XT_W5_OUT emptied);
#   - 400 updates.
# Usage: bash m27_setup.sh smoke | go
set -e
MODE=${1:-smoke}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
L26=$R/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_01-53-36_m26
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
if [ ! -f $E.pre_m27 ]; then
  cp $E $E.pre_m27; cp $B $B.pre_m27
fi
$PY $C/patch_m27.py $E.pre_m27 $E $B.pre_m27 $B      # always from the m26 sources (idempotent)
md5sum $E $B $E.pre_m27 $B.pre_m27
cd $R
mkdir -p checkpoints/m26
[ -f checkpoints/m26/model_6000.pt ] || cp $L26/model_6000.pt $L26/model_6000_jit.pt checkpoints/m26/
md5sum checkpoints/m26/model_6000.pt checkpoints/m26/model_6000_jit.pt
S=train/stages
sed -e 's#checkpoints/m25/model_5651.pt#checkpoints/m26/model_6000.pt#g' \
    -e 's#^STAGE_RUN_NAME="m26"#STAGE_RUN_NAME="m27"#' -e 's#^export XT_D2_RUN="m26"#export XT_D2_RUN="m27"#' \
    -e 's#^export XT_W5_OUT=.*#export XT_W5_OUT=""#' $S/m26.env > $S/m27.env
cat >> $S/m27.env <<'EOF'
# m27 (4 Dec, objective 5): from m26 @6000; launch lane (stand 0.5-1.5 s, straight step 5.5-7.5 m/s, 2 s window: progress reward, pitch / height costs, copy weight 0); wheel W 26-33 for 25 %, 37.5 for 10 %, 33-35 for 65 % of resets
export XT_W7_MIX="0.25,26.0,33.0,0.10,37.5"
export XT_M27_L="0.5,0.5,1.5,5.5,7.5,2.0"
export XT_M27_W_PROG="1.0"
export XT_M27_W_PITCH="1.0"
export XT_M27_PITCH_OK="3.0"
export XT_M27_W_H="0.5"
export XT_M27_LBCW="0.0"
EOF
diff $S/m26.env $S/m27.env || true
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m27"#STAGE_RUN_NAME="m27smk"#' $S/m27.env > $S/m27smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m27smk smoke > m27smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m27smoke.log
  tr '\r' '\n' < m27smoke.log | grep -a "m24 wheel\|posture teacher\|full resume from\|d2_frac_pteach\|d2_frac_m27\|m27_\|w5_W\|Learning iteration\|Error\|Traceback" | tail -30
  tail -2 m27smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m27smk_smoke
else
  tmux new -d -s claude_m27 "PYTHON=$PY bash train/run_stage.sh m27 > m27.log 2>&1; echo TRAIN_EXIT \$? >> m27.log"
  echo launched
fi
