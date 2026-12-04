#!/usr/bin/env bash
# Training machine (4 Dec, objective 5 stage 4 "m36"; team lead's mean-speed targets on rough ground). From m35 @6500:
#   m35's stack (teacher rt3q10 = graded shake rule, true climbs, gap floors, hinges, W9, C1) plus switches:
#     MILD  = XT_M35_MILD admitted rough teacher rows (e.g. "random_rough:19,obstacles:19" = all levels)
#     RW    = XT_M36_ROUGH_W "w[,cx]" copy weight on those rows above command cx ("" = as m35)
#     PIN   = XT_M36_PIN "name:lo:hi:p,..." share of robots pinned to rough rows at reset ("" = off)
#     OBSVX = XT_D2_OBS_VX "lo,hi" top-command range of the rough-tile cohort (m34 / m35: 5.6,7.0)
#   parent / anchors / hold targets stay m26 @6000.
#     REL   = XT_M36_REL "name:lo:hi,..." tiles whose rows get the RW copy weight (Codex 256: obstacles only); "" = all MILD
# Usage: bash m36_setup.sh smoke|go <run name> <start ckpt rel. m16p> <teacher jit> "<MILD>" "<RW>" "<PIN>" "<OBSVX>" [iters] ["<REL>"]
set -e
MODE=${1:-smoke}; NAME=$2; START=$3; TJ=$4; MILD=$5; RW=$6; PIN=$7; OBSVX=$8; ITERS=${9:-300}; REL=${10:-}; GAPOVR=${11:-}; OBSG=${12:-}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
test -f $R/$START || { echo "no start checkpoint $R/$START"; exit 2; }
test -f $TJ || { echo "no teacher $TJ"; exit 2; }
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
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
md5sum $E $B
cd $R
mkdir -p checkpoints/teachers
cp $TJ checkpoints/teachers/${NAME}_teacher.pt
md5sum $START checkpoints/teachers/${NAME}_teacher.pt
S=train/stages
sed -e "s#^STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/$START\"#" \
    -e "s#^STAGE_RUN_NAME=\"m35\"#STAGE_RUN_NAME=\"$NAME\"#" -e "s#^export XT_D2_RUN=\"m35\"#export XT_D2_RUN=\"$NAME\"#" \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e "s#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT=\"\${REPO}/checkpoints/teachers/${NAME}_teacher.pt\"#" \
    -e "s#^export XT_M35_MILD=.*#export XT_M35_MILD=\"$MILD\"#" $S/m35.env > $S/$NAME.env
[ -n "$GAPOVR" ] && sed -i "s#^export XT_M31_GAP=.*#export XT_M31_GAP=\"$GAPOVR\"#" $S/$NAME.env
[ -n "$OBSVX" ] && sed -i "s#^export XT_D2_OBS_VX=.*#export XT_D2_OBS_VX=\"$OBSVX\"#" $S/$NAME.env
cat >> $S/$NAME.env <<EOF
# $NAME (4 Dec, objective 5 stage 4, team lead's rough mean-speed targets): start $START; teacher $TJ; mild "$MILD";
# rough copy weight "$RW"; pin "$PIN"; rough-cohort top commands "$OBSVX"
export XT_M36_ROUGH_W="$RW"
export XT_M36_PIN="$PIN"
export XT_M36_REL="$REL"
export XT_M36_OBS_GAP="$OBSG"
EOF
diff $S/m35.env $S/$NAME.env || true
for v in XT_B_ANCHOR XT_B_INIT XT_D2_ANCHOR XT_D2_INIT XT_Y_ANCHOR; do
  f=$(grep "^export $v=" $S/$NAME.env | cut -d= -f2 | tr -d '"' | sed "s#\${REPO}#$R#")
  test -f "$f" && echo "anchor ok: $v -> $f $(md5sum < $f | cut -c1-8)" || echo "ANCHOR MISSING: $v -> $f"
done
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e "s#^STAGE_RUN_NAME=\"$NAME\"#STAGE_RUN_NAME=\"${NAME}smk\"#" $S/$NAME.env > $S/${NAME}smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh ${NAME}smk smoke > ${NAME}smoke.log 2>&1; echo "SMOKE_EXIT $?" >> ${NAME}smoke.log
  tr '\r' '\n' < ${NAME}smoke.log > /tmp/${NAME}smk.txt
  grep -a "INFO\] m3\|$NAME\|full resume\|posture teacher\|Traceback\|Error\|assert" /tmp/${NAME}smk.txt | head -14
  for k in "m35_slope_share" "m35_mild_share" "m36_rel_share" "m36_obs_gap_below" "m36_obs_gap_d_min" "m36_obs_gap:" "d2_frac_m35_mild" "d2_frac_m36_rough" "d2_rmse_m36_rough_legs" "restored terrain" "d2_frac_m35_climb" "d2_frac_pteach" "d2_rmse_pteach_legs" "d2_rmse_m35_mild_legs" "pinned_now" "e_flat_frac" "c1_calf_hip:" "b1_contact:" "m31_gap:" "w9_on_frac" "m34_fext:"; do
    echo "$k $(grep -a "$k" /tmp/${NAME}smk.txt | awk '{printf " %s", $NF}')"
  done
  tail -2 ${NAME}smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*${NAME}smk_smoke
else
  tmux new -d -s claude_${NAME}_train "PYTHON=$PY bash train/run_stage.sh $NAME > $NAME.log 2>&1; echo TRAIN_EXIT \$? >> $NAME.log"
  echo launched
fi
