#!/usr/bin/env bash
# Training machine (4 Dec night): DIAGNOSTIC run "m30d" = m30's stage env + XT_M30_DIAG=1 (patch_m30d.py), started from
# a given checkpoint, 4096 envs, ITERS updates; prints "M30D {json}" lines (own calf-hip fold exposure / hits per lag,
# b4, W bin, mirror, payload, terrain, command bin). Not a candidate run: its checkpoints are deleted afterwards.
# Waits until the m30 training has exited (GPU free). Usage: bash m30d_setup.sh <resume ckpt path rel. to m16p> [iters]
set -e
CK=${1:-checkpoints/m26/model_6000.pt}; ITERS=${2:-30}
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj5
until grep -a -q TRAIN_EXIT $R/m30.log 2>/dev/null || [ -f $R/m30.log.gz ]; do sleep 30; done
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
cp $E $E.m30_live
$PY $C/patch_m30d.py $E.m30_live $E
cd $R
S=train/stages
sed -e 's#^STAGE_RUN_NAME="m30"#STAGE_RUN_NAME="m30d"#' -e 's#^export XT_D2_RUN="m30"#export XT_D2_RUN="m30d"#' \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=$ITERS#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    -e "s#^STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/$CK\"#" $S/m30.env > $S/m30d.env
echo 'export XT_M30_DIAG="1"' >> $S/m30d.env
echo 'export XT_M30_DIAG_EVERY="1000"' >> $S/m30d.env
diff $S/m30.env $S/m30d.env || true
PYTHON=$PY bash train/run_stage.sh m30d > m30d.log 2>&1; echo "TRAIN_EXIT $?" >> m30d.log
# restore the m30 env source (the diagnostic switch is off by default anyway)
cp xterra_loco/mjlab/$E.m30_live xterra_loco/mjlab/$E
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m30d
tr '\r' '\n' < m30d.log | grep -a "^M30D" | tail -1 > $C/m30d_last.txt
echo M30D_EXIT >> m30d.log
