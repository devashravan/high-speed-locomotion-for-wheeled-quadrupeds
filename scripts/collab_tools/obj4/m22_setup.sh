#!/usr/bin/env bash
# Training machine (autopilot 3 Dec, objective 4): install the m22 patch (options off by default), build the stage and
# run a smoke test. m22 = from m20b @5033 (parent + anchor), teacher = m20b + the objective-2 calf limit (labels on flat
# unloaded straight rows only, as m20b), + drifting delay on 35 % of envs (0-20 ms, hold 20-500 ms) with copy weight
# x0.1 on those rows.
set -e
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj4
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; B=rl/joint_bc.py
cp $E $E.pre_m22; cp $B $B.pre_m22
cp $C/phase4_arm21s_env_cfg_m22.py $E; cp $C/joint_bc_m22.py $B
md5sum $E $B
cd $R
L=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m20b | tail -1)
mkdir -p checkpoints/m20b; cp $L/model_5033.pt checkpoints/m20b/model_5033.pt; cp $L/model_5033_jit.pt checkpoints/m20b/model_5033_jit.pt
$PY -W ignore ~/claude_stab/smooth_opt/smooth.py checkpoints/m20b/model_5033_jit.pt checkpoints/teachers/smoothc06_m20b_for_m22.pt 1 0.6 1000 1000 1000 1000 0
S=train/stages
sed -e 's#checkpoints/m18v/model_4724.pt#checkpoints/m20b/model_5033.pt#g' \
    -e 's#^STAGE_RUN_NAME="m20b"#STAGE_RUN_NAME="m22"#' -e 's#^export XT_D2_RUN="m20b"#export XT_D2_RUN="m22"#' \
    -e 's#teachers/smoothc06_for_m20.pt#teachers/smoothc06_m20b_for_m22.pt#' $S/m20b.env > $S/m22.env
cat >> $S/m22.env <<'EOF'
# m22 (3 Dec night, objective 4): from m20b; drifting actuator delay (0-20 ms, hold 20-500 ms log-uniform) on 35 % of envs, copy weight x0.1 there
export XT_B4_JIT_FRAC="0.35"
export XT_B4_JIT_MAX="4"
export XT_B4_TAU="20,500"
export XT_B4_JIT_BCW="0.1"
EOF
diff $S/m20b.env $S/m22.env || true
df -Pm / | tail -1
PYTHON=$PY timeout 900 bash train/run_stage.sh m22 smoke > m22smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m22smoke.log
tr '\r' '\n' < m22smoke.log | grep -a "b4_jit_frac\|b1_lag\|Learning iteration\|Error\|error\|Traceback" | tail -12
tail -3 m22smoke.log
