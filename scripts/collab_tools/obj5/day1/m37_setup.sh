#!/usr/bin/env bash
# m37 (5 Dec, sim2real plan 263): one combined fine-tune from m36b @6997 with hardware-like perturbations.
# Recipe = m36b's stage file (teacher rt3r25 on flat / climb / rough rows, holds on m26 @6000) + patch_m37 switches,
# start m36b @6997. Control arm: the same with the m37 switches empty (equal-budget continuation).
# Usage: bash m37_setup.sh smoke|go <name> <iters> "<MISS>" "<KP>" "<OS>" [lr]
set -e
MODE=$1; NAME=$2; ITERS=$3; MISS=$4; KP=$5; OS=$6; LR=${7:-1e-5}
H=$HOME/claude_stab; R=$H/m16p; PY=$HOME/venvs/dhav/bin/python; C=$H/obj5
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py; L=actuator/measured_leg.py
# code = m36b's patch chain (as m36_setup.sh) + patch_m37 on the env cfg and the leg actuator
$PY $C/patch_m28.py $E.pre_m27 $E.m28tmp $B.pre_m27 $B.m28tmp
$PY $C/patch_m30.py $E.m28tmp $E.m30tmp
$PY $C/patch_m31.py $E.m30tmp $E.m31tmp
$PY $C/patch_m34.py $E.m31tmp $E.m34tmp
$PY $C/patch_m35.py $E.m34tmp $E.m35tmp
$PY $C/patch_m36.py $E.m35tmp $E
$PY $C/patch_m29.py $B.m28tmp $B.m29tmp
$PY $C/patch_m32.py $B.m29tmp $B.m32tmp
$PY $C/patch_m35b.py $B.m32tmp $B.m35tmp
$PY $C/patch_m36b.py $B.m35tmp $B
rm -f $E.m28tmp $E.m30tmp $E.m31tmp $E.m34tmp $E.m35tmp $B.m28tmp $B.m29tmp $B.m32tmp $B.m35tmp
[ -f $L.pre_m37 ] || cp $L $L.pre_m37
cp $L.pre_m37 $L
$PY $C/day1/patch_m37.py $E $L
md5sum $E $B $L
cd $R
mkdir -p checkpoints/m36b
[ -f checkpoints/m36b/model_6997.pt ] || cp logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_16-38-30_m36b/model_6997.pt checkpoints/m36b/
S=train/stages
grep -v "^#" $S/m36b.env | sed \
    -e "s#^STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/checkpoints/m36b/model_6997.pt\"#" \
    -e "s#^STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"$NAME\"#" -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"$NAME\"#" \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e "s#^export XT_D2_LR=.*#export XT_D2_LR=\"$LR\"#" -e "s#^export XT_B_LR=.*#export XT_B_LR=\"$LR\"#" \
    -e "s#^export XT_D2_SAVE=.*#export XT_D2_SAVE=\"50\"#" > $S/$NAME.env
cat >> $S/$NAME.env <<EOF
# $NAME (5 Dec, sim2real plan 263): from m36b @6997 with m36b's recipe; missed ticks "$MISS", gain spread "$KP",
# overspeed braking floor "$OS"; LR $LR
export XT_M37_MISS="$MISS"
export XT_M37_KP="$KP"
export XT_M37_OS="$OS"
EOF
grep -n "STAGE_RESUME\|XT_D2_P_JIT\|XT_D2_LR\|XT_M37\|STAGE_ITERS" $S/$NAME.env
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e "s#^STAGE_RUN_NAME=\"$NAME\"#STAGE_RUN_NAME=\"${NAME}smk\"#" $S/$NAME.env > $S/${NAME}smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh ${NAME}smk smoke > ${NAME}smoke.log 2>&1; echo "SMOKE_EXIT $?" >> ${NAME}smoke.log
  tr '\r' '\n' < ${NAME}smoke.log > /tmp/${NAME}smk.txt
  grep -a "INFO\] m3[67]\|Traceback\|Error\|assert\|full resume" /tmp/${NAME}smk.txt | head -12
  for k in m37_miss_share m37_pert_share d2_frac_b4_jit b4_jit_frac "Learning iteration"; do
    echo "$k $(grep -a "$k" /tmp/${NAME}smk.txt | tail -3 | awk '{printf " %s", $NF}')"; done
  tail -2 ${NAME}smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*${NAME}smk_smoke
else
  tmux new -d -s claude_${NAME}_train "PYTHON=$PY bash train/run_stage.sh $NAME > $NAME.log 2>&1; echo TRAIN_EXIT \$? >> $NAME.log"
  echo launched
fi
