#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, "m30"; plans/obj5_deep_analysis.md section 11e; team lead: "Yes, build and
# smoke"). From m26 @6000 (resume, parent, anchor):
#   - teacher X6 k3 (x6teach.py: model_5500 + T6's continuous command feedback, k 3; no wheel view change, no command
#     threshold, no knowledge of W) on every straight flat-unloaded and climbing row (as m29 used T6); everything else
#     held to m26 @6000; turn rows f112 (unchanged);
#   - wheel limit W per env at reset only: 50 % in 33-35, 50 % in 26-40 (low end 30 -> 26 over 100 updates), as m29;
#   - NEW (patch_m30.py): own calf-hip contact ends the episode (C1 port, XT_M30_CALFHIP=1) and the knee flexion hinge
#     at the knee's no-load speed (XT_M30_W_FLEX=0.25, width 1 rad/s);
#   - wheel bound (patch_m29 XT_W9_WB) OFF (stage 2).
# Usage: bash m30_setup.sh smoke|go [iters] [W_FLEX]
set -e
MODE=${1:-smoke}; ITERS=${2:-400}; WFLEX=${3:-0.25}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
# m26 sources = the .pre_m27 backups; m28 port, then m30 on the env and m29 (bound, off) on joint_bc
$PY $C/patch_m28.py $E.pre_m27 $E.m28tmp $B.pre_m27 $B.m28tmp
$PY $C/patch_m30.py $E.m28tmp $E
$PY $C/patch_m29.py $B.m28tmp $B
rm -f $E.m28tmp $B.m28tmp
md5sum $E $B
cd $R
mkdir -p checkpoints/teachers
cp $C/pk/x6k3_teacher.pt checkpoints/teachers/x6k3_for_m30.pt
md5sum checkpoints/m26/model_6000.pt checkpoints/teachers/x6k3_for_m30.pt
S=train/stages
sed -e 's#checkpoints/m25/model_5651.pt#checkpoints/m26/model_6000.pt#g' \
    -e 's#^STAGE_RUN_NAME="m26"#STAGE_RUN_NAME="m30"#' -e 's#^export XT_D2_RUN="m26"#export XT_D2_RUN="m30"#' \
    -e "s#^STAGE_ITERS=400#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=\"400\"#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=\"400\"#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e 's#^export XT_W5_OUT=.*#export XT_W5_OUT=""#' \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/teachers/x6k3_for_m30.pt"#' $S/m26.env > $S/m30.env
cat >> $S/m30.env <<EOF
# m30 (4 Dec, objective 5): from m26 @6000; teacher X6 k3 on straight flat / climbing rows; W at reset as m29; own calf-hip termination + knee flexion hinge at no-load (weight $WFLEX); no wheel bound
export XT_W8="0.5,33.0,35.0,26.0,40.0"
export XT_W8_RAMP="100,30.0"
export XT_W8_CHG=""
export XT_W8_TEACH=""
export XT_W8_TURN="0"
export XT_W9_WB=""
export XT_M30_CALFHIP="1"
export XT_M30_W_FLEX="$WFLEX"
export XT_M30_FLEX_WIDTH="1.0"
EOF
diff $S/m26.env $S/m30.env || true
grep -n "XT_D2_P_JIT\|XT_D2_P_CX\|XT_D2_LAUNCH_W\|XT_D2_E_FLAT\|XT_D2_BAND_W\|XT_W6_SLOPE_TEACH\|STAGE_RESUME\|XT_M2_MIRROR" $S/m30.env
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m30"#STAGE_RUN_NAME="m30smk"#' $S/m30.env > $S/m30smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m30smk smoke > m30smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m30smoke.log
  tr '\r' '\n' < m30smoke.log | grep -a "full resume from\|posture teacher\|m30\|c1_calf_hip\|w8_buf_mean\|d2_frac_pteach\|d2_rmse_pteach\|b1_contact:\|limb_contact:\|Learning iteration\|Error\|Traceback\|assert" | tail -45
  tail -3 m30smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m30smk_smoke
else
  tmux new -d -s claude_m30 "PYTHON=$PY bash train/run_stage.sh m30 > m30.log 2>&1; echo TRAIN_EXIT \$? >> m30.log"
  echo launched
fi
