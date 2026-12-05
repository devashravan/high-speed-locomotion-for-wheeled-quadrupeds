#!/usr/bin/env bash
# m39 (5 Dec, sim2real): m38's recipe (from m36b @6997, teacher g04, LR 1e-5, 300 updates) PLUS motor randomisation:
# 35 % of envs: leg torque x U(0.8, 1.0) and no-load speed x U(0.85, 1.0) (weak battery / hot windings);
# 20 % of envs: braking floor above no-load, alpha U(0.3, 1.0) (back-EMF). Perturbed envs -> copy weight x0.1.
# Waits for m38 to free the GPU. Code = the m36b patch chain + patch_m37 (with XT_M37_MOTOR).
set -e
H=$HOME/claude_stab; R=$H/m16p; PY=$HOME/venvs/dhav/bin/python; C=$H/obj5
until grep -q TRAIN_EXIT $R/m38.log 2>/dev/null; do sleep 30; done
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py; L=actuator/measured_leg.py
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
cp $L.pre_m37 $L
$PY $C/day1/patch_m37.py $E $L
md5sum $E $B $L
cd $R
S=train/stages
sed -e "s#^STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"m39\"#" -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"m39\"#" $S/m38.env > $S/m39.env
cat >> $S/m39.env <<EOF
# m39 (5 Dec): m38 + weaker-motor randomisation and braking above no-load
export XT_M37_MOTOR="0.35,0.8,1.0,0.85,1.0"
export XT_M37_OS="0.2,0.3,1.0"
EOF
grep -n "STAGE_RESUME\|P_JIT\|XT_D2_LR\|STAGE_ITERS\|XT_M37\|RUN_NAME" $S/m39.env
PYTHON=$PY timeout 900 bash train/run_stage.sh m39 smoke > m39smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m39smoke.log
tr '\r' '\n' < m39smoke.log | grep -a "INFO\] m37\|Traceback\|Error\|m37_motor_tscale\|m37_pert_share\|SMOKE_EXIT" | tail -8
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m39_smoke
grep -q "SMOKE_EXIT 0" m39smoke.log || { echo SMOKE_FAILED; exit 3; }
tmux new -d -s claude_m39_train "PYTHON=$PY bash train/run_stage.sh m39 > m39.log 2>&1; echo TRAIN_EXIT \$? >> m39.log"
echo m39 launched
