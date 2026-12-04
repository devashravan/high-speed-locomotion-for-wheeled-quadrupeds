#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, teacher route "m25", team lead's choice "Flat-rows training fix"):
#   start = parent = anchor = m22 @5342; new wheel in every env (actual max W: 36 at start, 33-35 from update 40, endpoints
#   on half the resets); teacher g1 (gsat.py on m22: shown wheel speed raised only when the wheels are maxed out) labels
#   ONLY flat, unloaded, straight rows (XT_D2_E_FLAT=1, XT_D2_BAND_W=-1, as m20b); every obstacle / rough / loaded row
#   copies plain m22; turn rows copy the folded policy f112 (turns 0.49-0.50 rad/s under the new wheel vs m22's 0.42);
#   drifting-delay rows keep m22's x0.1 copy weight; 310 updates, LR 2e-5, copy lambda 1000.
# Usage: bash m25_setup.sh smoke | go
set -e
MODE=${1:-smoke}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5; T=$R/checkpoints/teachers
cd $R
cp ~/claude_stab/ckpt/pkg_w5_g1/final.pt $T/g1_for_m25.pt
cp $C/f112_final.pt $T/f112_turn_for_m25.pt
md5sum $T/g1_for_m25.pt $T/f112_turn_for_m25.pt checkpoints/m22/model_5342.pt
S=train/stages
sed -e 's#^STAGE_RUN_NAME="m24p"#STAGE_RUN_NAME="m25"#' -e 's#^export XT_D2_RUN="m24p"#export XT_D2_RUN="m25"#' \
    -e 's#^STAGE_ITERS=500#STAGE_ITERS=310#' -e 's#^export XT_D2_ITERS="500"#export XT_D2_ITERS="310"#' \
    -e 's#^export XT_D2_UPDATES="500"#export XT_D2_UPDATES="310"#' \
    -e 's#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT="${REPO}/checkpoints/teachers/g1_for_m25.pt"#' \
    -e 's#^export XT_D2_TURN_JIT=.*#export XT_D2_TURN_JIT="${REPO}/checkpoints/teachers/f112_turn_for_m25.pt"#' \
    -e 's#^export XT_D2_TURN_PARENT="1"#export XT_D2_TURN_PARENT="0"#' \
    -e 's#^export XT_W5_SCHED=.*#export XT_W5_SCHED="0:36:36,40:33:35,310:33:35"#' \
    -e 's#^export XT_W5_BCW=.*#export XT_W5_BCW="1.0"#' $S/m24p.env > $S/m25.env
sed -i 's#^\# m24p (4 Dec.*#\# m25 (4 Dec, objective 5 teacher route): teacher g1 on flat unloaded straight rows, m22 elsewhere, f112 on turn rows; wheel W 36 -> 33-35 by update 40#' $S/m25.env
diff $S/m24p.env $S/m25.env || true
grep -n "E_FLAT\|BAND_W\|P_CX=\|STAGE_RESUME\|XT_D2_ANCHOR\|XT_D2_INIT\|B4_JIT_FRAC" $S/m25.env
df -Pm / | tail -1
if [ "$MODE" = smoke ]; then
  sed -e 's#^STAGE_RUN_NAME="m25"#STAGE_RUN_NAME="m25smk"#' $S/m25.env > $S/m25smk.env
  echo 'export XT_W5_SCHED="0:36:36,4:33:35"' >> $S/m25smk.env
  PYTHON=$PY timeout 900 bash train/run_stage.sh m25smk smoke > m25smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m25smoke.log
  tr '\r' '\n' < m25smoke.log | grep -a "m24 wheel\|teacher vs parent\|posture teacher\|turn teacher\|Learning iteration\|Error\|error\|Traceback" | tail -12
  tail -2 m25smoke.log
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m25smk_smoke
else
  tmux new -d -s claude_m25 "PYTHON=$PY bash train/run_stage.sh m25 > m25.log 2>&1; echo TRAIN_EXIT \$? >> m25.log"
  sleep 90; tr '\r' '\n' < m25.log | grep -a "m24 wheel\|Learning iteration\|Traceback" | tail -4
fi
