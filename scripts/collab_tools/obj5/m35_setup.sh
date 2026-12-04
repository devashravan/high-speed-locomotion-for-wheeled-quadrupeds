#!/usr/bin/env bash
# Training machine (4 Dec, objective 5 stage 3 "m35", Codex 254 narrow 2b + the team lead's proportional shake rule):
#   resume m34 @6399; parent / anchors / hold targets stay m26 @6000 (as m31-m34);
#   teacher = rt3q10 = slope teacher rt3s35 with the proportional shake rule inside (X6Q kq 1.0, after X6's feedback);
#   teacher rows = flat unloaded straight rows (as m34) + TRUE climbs (slope column, least nose-up tilt over 6 frames)
#   + admitted mild-rough rows (XT_M35_MILD, unloaded, command > XT_M35_MILD_CX) (patch_m35.py + patch_m35b.py);
#   everything else held to m26 (payload, severe rough, a15 course, steering); W9 (W >= 31), C1, both knee hinges and the
#   lag / push gap floors kept from m34.
# Usage: bash m35_setup.sh smoke|go <start ckpt rel. to m16p> <teacher jit (abs)> "<MILD>" [iters] [mild_cx]
set -e
MODE=${1:-smoke}; START=$2; TJ=$3; MILD=$4; ITERS=${5:-300}; MCX=${6:-3.0}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
test -f $R/$START || { echo "no start checkpoint $R/$START"; exit 2; }
test -f $TJ || { echo "no teacher $TJ"; exit 2; }
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
$PY $C/patch_m28.py $E.pre_m27 $E.m28tmp $B.pre_m27 $B.m28tmp
$PY $C/patch_m30.py $E.m28tmp $E.m30tmp
$PY $C/patch_m31.py $E.m30tmp $E.m31tmp
$PY $C/patch_m34.py $E.m31tmp $E.m34tmp
$PY $C/patch_m35.py $E.m34tmp $E
$PY $C/patch_m29.py $B.m28tmp $B.m29tmp
$PY $C/patch_m32.py $B.m29tmp $B.m32tmp
$PY $C/patch_m35b.py $B.m32tmp $B
rm -f $E.m28tmp $E.m30tmp $E.m31tmp $E.m34tmp $B.m28tmp $B.m29tmp $B.m32tmp
md5sum $E $B
cd $R
mkdir -p checkpoints/teachers
cp $TJ checkpoints/teachers/m35_teacher.pt
md5sum $START checkpoints/teachers/m35_teacher.pt
S=train/stages
sed -e "s#^STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/$START\"#" \
    -e 's#^STAGE_RUN_NAME="m34"#STAGE_RUN_NAME="m35"#' -e 's#^export XT_D2_RUN="m34"#export XT_D2_RUN="m35"#' \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/teachers/m35_teacher.pt"#' $S/m34.env > $S/m35.env
cat >> $S/m35.env <<EOF
# m35 (4 Dec, objective 5 stage 3, Codex 254 narrow 2b + proportional shake rule): start $START; teacher rt3q10 ($TJ);
# teacher rows = flat unloaded straight + true climbs (slope column, history-min tilt) + mild rough "$MILD" (cmd > $MCX)
export XT_M35="1"
export XT_M35_MILD="$MILD"
export XT_M35_MILD_CX="$MCX"
EOF
diff $S/m34.env $S/m35.env || true
for v in XT_B_ANCHOR XT_B_INIT XT_D2_ANCHOR XT_D2_INIT XT_Y_ANCHOR; do
  f=$(grep "^export $v=" $S/m35.env | cut -d= -f2 | tr -d '"' | sed "s#\${REPO}#$R#")
  test -f "$f" && echo "anchor ok: $v -> $f $(md5sum < $f | cut -c1-8)" || echo "ANCHOR MISSING: $v -> $f"
done
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m35"#STAGE_RUN_NAME="m35smk"#' $S/m35.env > $S/m35smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m35smk smoke > m35smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m35smoke.log
  tr '\r' '\n' < m35smoke.log > /tmp/m35smk.txt
  grep -a "INFO\] m3\|m35\|full resume\|posture teacher\|Traceback\|Error\|assert" /tmp/m35smk.txt | head -14
  for k in "m35_slope_share" "m35_mild_share" "m35_tile_moved" "m35_buf_slope" "m35_buf_mild" "d2_frac_m35_climb" "d2_frac_m35_mild" "d2_frac_m35_old_only" "d2_frac_m35_new_only" "m35_w9_climb_clip_frac" "m35_w9_climb_clip_mag" "d2_frac_pteach" "d2_rmse_pteach_legs" "d2_rmse_pteach_wheels" "d2_rmse_m35_mild_legs" "d2_rmse_m35_climb_legs" "d2_frac_m32_hold" "e_flat_frac" "c1_calf_hip:" "m31_gap:" "w9_on_frac" "m34_fext:"; do
    echo "$k $(grep -a "$k" /tmp/m35smk.txt | awk '{printf " %s", $NF}')"
  done
  tail -2 m35smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m35smk_smoke
else
  tmux new -d -s claude_m35 "PYTHON=$PY bash train/run_stage.sh m35 > m35.log 2>&1; echo TRAIN_EXIT \$? >> m35.log"
  echo launched
fi
