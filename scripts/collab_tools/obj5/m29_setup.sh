#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, "m29"; plans/obj5_deep_analysis.md sections 8-10; team lead: "Yes, build and
# smoke"). From m26 @6000 (resume, parent, anchor):
#   - teacher T6 (t4teach.py mode 2, kfb 2: m22 + speed-consistent wheel view + continuous command feedback; no command
#     threshold, no knowledge of W) on every straight flat-unloaded and climbing row (as m26 used g1); everything else
#     held to m26 @6000; turn rows f112 (unchanged);
#   - wheel limit W per env at reset only: 50 % in 33-35, 50 % in 26-40 (low end ramped 30 -> 26 over 100 updates)
#     (friend's recipe, patch_m28.py XT_W8 / XT_W8_RAMP; mid-episode changes OFF; W-aware teacher OFF);
#   - optional wheel bound relative to each transition's W (patch_m29.py XT_W9_WB = "alpha,frac,ramp,weight"; "" = off).
# Usage: bash m29_setup.sh smoke|go [W9_WB] [iters]
set -e
MODE=${1:-smoke}; WB=${2:-}; ITERS=${3:-400}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
# m26 sources = the .pre_m27 backups; m28 port first, then the m29 bound on top
$PY $C/patch_m28.py $E.pre_m27 $E $B.pre_m27 $B.m28tmp
$PY $C/patch_m29.py $B.m28tmp $B
rm -f $B.m28tmp
md5sum $E $B
cd $R
mkdir -p checkpoints/teachers
cp $C/pk/t6k2_teacher.pt checkpoints/teachers/t6k2_for_m29.pt
md5sum checkpoints/m26/model_6000.pt checkpoints/teachers/t6k2_for_m29.pt
S=train/stages
sed -e 's#checkpoints/m25/model_5651.pt#checkpoints/m26/model_6000.pt#g' \
    -e 's#^STAGE_RUN_NAME="m26"#STAGE_RUN_NAME="m29"#' -e 's#^export XT_D2_RUN="m26"#export XT_D2_RUN="m29"#' \
    -e "s#^STAGE_ITERS=400#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=\"400\"#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=\"400\"#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e 's#^export XT_W5_OUT=.*#export XT_W5_OUT=""#' \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/teachers/t6k2_for_m29.pt"#' $S/m26.env > $S/m29.env
cat >> $S/m29.env <<EOF
# m29 (4 Dec, objective 5): from m26 @6000; teacher T6 (no command threshold) on straight flat / climbing rows; W at reset: 50 % 33-35, 50 % 26-40 (low end 30 -> 26 over 100 updates); wheel bound relative to W: "$WB"
export XT_W8="0.5,33.0,35.0,26.0,40.0"
export XT_W8_RAMP="100,30.0"
export XT_W8_CHG=""
export XT_W8_TEACH=""
export XT_W8_TURN="0"
export XT_W9_WB="$WB"
EOF
diff $S/m26.env $S/m29.env || true
grep -n "XT_D2_P_CX\|XT_D2_LAUNCH_W\|XT_D2_E_FLAT\|XT_D2_BAND_W\|XT_W6_SLOPE_TEACH\|XT_W5_SCHED\|STAGE_RESUME\|XT_D2_ANCHOR\|XT_Y_ANCHOR\|XT_B_ANCHOR\|XT_D2_INIT\|XT_B_INIT" $S/m29.env
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m29"#STAGE_RUN_NAME="m29smk"#' $S/m29.env > $S/m29smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m29smk smoke > m29smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m29smoke.log
  tr '\r' '\n' < m29smoke.log | grep -a "full resume from\|posture teacher\|w8_\|w9_\|w5_W\|d2_frac_pteach\|d2_rmse_pteach\|b1_contact:\|Learning iteration\|Error\|Traceback" | tail -40
  tail -2 m29smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m29smk_smoke
else
  tmux new -d -s claude_m29 "PYTHON=$PY bash train/run_stage.sh m29 > m29.log 2>&1; echo TRAIN_EXIT \$? >> m29.log"
  echo launched
fi
