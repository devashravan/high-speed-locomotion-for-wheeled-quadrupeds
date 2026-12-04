#!/usr/bin/env bash
# Training machine (4 Dec night, objective 5 stage 2 "m31"; Codex 249). From a start checkpoint (resume, parent, anchor):
#   - teacher = a motor-rule-compliant wrapper of X6 k3 (wheel drive cap + rear-knee earlier-return trim; file given),
#     on straight flat-unloaded and climbing rows, as m30; everything else held to the start checkpoint; f112 turns;
#   - W at reset as m29 / m30; C1 own calf-hip termination + knee flexion hinge (m30) kept;
#   - NEW (patch_m31.py): wheel-gap floor per actuator lag on flat unloaded rows commanded > 3 m/s (XT_M31_GAP).
# Usage: bash m34_setup.sh smoke|go <start ckpt rel. to m16p> <teacher jit (abs path)> "<f0,f2,f4,f6,width,weight>" [iters] "<HOLDFIX>"
set -e
MODE=${1:-smoke}; START=$2; TJ=$3; GAP=$4; ITERS=${5:-400}; HF=$6; WB=$7; FX=$8
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
test -f $R/$START || { echo "no start checkpoint $R/$START"; exit 2; }
test -f $TJ || { echo "no teacher $TJ"; exit 2; }
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
$PY $C/patch_m28.py $E.pre_m27 $E.m28tmp $B.pre_m27 $B.m28tmp
$PY $C/patch_m30.py $E.m28tmp $E.m30tmp
$PY $C/patch_m31.py $E.m30tmp $E.m31tmp
$PY $C/patch_m34.py $E.m31tmp $E
$PY $C/patch_m29.py $B.m28tmp $B.m29tmp
$PY $C/patch_m32.py $B.m29tmp $B
rm -f $E.m28tmp $E.m30tmp $E.m31tmp $B.m28tmp $B.m29tmp
md5sum $E $B
cd $R
mkdir -p checkpoints/teachers
cp $TJ checkpoints/teachers/m34_teacher.pt
md5sum $START checkpoints/teachers/m34_teacher.pt
S=train/stages
# m34 continues a checkpoint (e.g. m33 @6100): only the RESUME point changes; the parent / anchors / hold targets stay
# m26 @6000 as in m31-m33 (the held-row corrections are applied to m26's targets; a corrected parent would double them).
sed -e "s#^STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/$START\"#" \
    -e 's#^STAGE_RUN_NAME="m30"#STAGE_RUN_NAME="m34"#' -e 's#^export XT_D2_RUN="m30"#export XT_D2_RUN="m34"#' \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/teachers/m34_teacher.pt"#' $S/m30.env > $S/m34.env
cat >> $S/m34.env <<EOF
# m34 (4 Dec night, objective 5 stage 2d: m33 + front-knee extension hinge XT_M34; m32 + student wheel hinge XT_W9_WB; m31 + held-row corrections XT_M32_HOLDFIX): start $START; teacher = rule-compliant X6 wrapper ($TJ); wheel-gap floor per lag "$GAP"
export XT_M31_GAP="$GAP"
export XT_M32_HOLDFIX="$HF"
export XT_W9_WB="$WB"
export XT_M34_W_FEXT="$(echo $FX | cut -d, -f1)"
export XT_M34_FEXT_WIDTH="$(echo $FX | cut -d, -f2)"
export XT_M34_FEXT_ONSET="$(echo $FX | cut -d, -f3)"
EOF
diff $S/m30.env $S/m34.env || true
grep -n "STAGE_RESUME\|XT_D2_P_JIT\|XT_Y_ANCHOR\|XT_B_ANCHOR\|XT_D2_ANCHOR\|XT_D2_INIT\|XT_B_INIT\|XT_M30\|XT_M31\|XT_W8=" $S/m34.env
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m34"#STAGE_RUN_NAME="m34smk"#' $S/m34.env > $S/m34smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m34smk smoke > m34smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m34smoke.log
  tr '\r' '\n' < m34smoke.log > /tmp/m34smk.txt
  grep -a "INFO\] m3\|m34\|full resume\|posture teacher\|Traceback\|Error\|assert" /tmp/m34smk.txt | head -12
  for k in "c1_calf_hip:" "b1_contact:" "m31_gap:" "m31_gap_below_lag0" "m31_gap_below_lag2" "m31_gap_d_mean" "d2_frac_pteach" "d2_rmse_pteach_legs" "d2_rmse_pteach_wheels" "d2_frac_m32_hold" "d2_frac_m32_cap" "w9_on_frac" "w9_excess" "w9_alpha" "m34_fext_over_share" "m34_fext:"; do
    echo "$k $(grep -a "$k" /tmp/m34smk.txt | awk '{printf " %s", $NF}')"
  done
  tail -2 m34smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m34smk_smoke
else
  tmux new -d -s claude_m34 "PYTHON=$PY bash train/run_stage.sh m34 > m34.log 2>&1; echo TRAIN_EXIT \$? >> m34.log"
  echo launched
fi
