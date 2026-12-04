#!/usr/bin/env bash
# Training machine (4 Dec night, objective 5 stage 2 "m31"; Codex 249). From a start checkpoint (resume, parent, anchor):
#   - teacher = a motor-rule-compliant wrapper of X6 k3 (wheel drive cap + rear-knee earlier-return trim; file given),
#     on straight flat-unloaded and climbing rows, as m30; everything else held to the start checkpoint; f112 turns;
#   - W at reset as m29 / m30; C1 own calf-hip termination + knee flexion hinge (m30) kept;
#   - NEW (patch_m31.py): wheel-gap floor per actuator lag on flat unloaded rows commanded > 3 m/s (XT_M31_GAP).
# Usage: bash m32_setup.sh smoke|go <start ckpt rel. to m16p> <teacher jit (abs path)> "<f0,f2,f4,f6,width,weight>" [iters] "<HOLDFIX>"
set -e
MODE=${1:-smoke}; START=$2; TJ=$3; GAP=$4; ITERS=${5:-400}; HF=$6
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
test -f $R/$START || { echo "no start checkpoint $R/$START"; exit 2; }
test -f $TJ || { echo "no teacher $TJ"; exit 2; }
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
$PY $C/patch_m28.py $E.pre_m27 $E.m28tmp $B.pre_m27 $B.m28tmp
$PY $C/patch_m30.py $E.m28tmp $E.m30tmp
$PY $C/patch_m31.py $E.m30tmp $E
$PY $C/patch_m29.py $B.m28tmp $B.m29tmp
$PY $C/patch_m32.py $B.m29tmp $B
rm -f $E.m28tmp $E.m30tmp $B.m28tmp $B.m29tmp
md5sum $E $B
cd $R
mkdir -p checkpoints/teachers
cp $TJ checkpoints/teachers/m32_teacher.pt
md5sum $START checkpoints/teachers/m32_teacher.pt
S=train/stages
sed -e "s#checkpoints/m26/model_6000.pt#$START#g" \
    -e 's#^STAGE_RUN_NAME="m30"#STAGE_RUN_NAME="m32"#' -e 's#^export XT_D2_RUN="m30"#export XT_D2_RUN="m32"#' \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/teachers/m32_teacher.pt"#' $S/m30.env > $S/m32.env
cat >> $S/m32.env <<EOF
# m32 (4 Dec night, objective 5 stage 2b: m31 + held-row corrections XT_M32_HOLDFIX): start $START; teacher = rule-compliant X6 wrapper ($TJ); wheel-gap floor per lag "$GAP"
export XT_M31_GAP="$GAP"
export XT_M32_HOLDFIX="$HF"
EOF
diff $S/m30.env $S/m32.env || true
grep -n "STAGE_RESUME\|XT_D2_P_JIT\|XT_Y_ANCHOR\|XT_B_ANCHOR\|XT_D2_ANCHOR\|XT_D2_INIT\|XT_B_INIT\|XT_M30\|XT_M31\|XT_W8=" $S/m32.env
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m32"#STAGE_RUN_NAME="m32smk"#' $S/m32.env > $S/m32smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m32smk smoke > m32smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m32smoke.log
  tr '\r' '\n' < m32smoke.log > /tmp/m32smk.txt
  grep -a "INFO\] m3\|m32\|full resume\|posture teacher\|Traceback\|Error\|assert" /tmp/m32smk.txt | head -12
  for k in "c1_calf_hip:" "b1_contact:" "m31_gap:" "m31_gap_below_lag0" "m31_gap_below_lag2" "m31_gap_d_mean" "d2_frac_pteach" "d2_rmse_pteach_legs" "d2_rmse_pteach_wheels" "d2_frac_m32_hold" "d2_frac_m32_cap" "d2_frac_m32_trim"; do
    echo "$k $(grep -a "$k" /tmp/m32smk.txt | awk '{printf " %s", $NF}')"
  done
  tail -2 m32smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m32smk_smoke
else
  tmux new -d -s claude_m32 "PYTHON=$PY bash train/run_stage.sh m32 > m32.log 2>&1; echo TRAIN_EXIT \$? >> m32.log"
  echo launched
fi
