#!/usr/bin/env bash
# Training machine (4 Dec, drift fix step 2): install the m23 env patch (options off by default; m22 stages unchanged),
# build m23 (fix) and m23c (control = m22 recipe continued) from m22 @5342, smoke-test m23.
set -e
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj4
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
cp $E $E.pre_m23; cp $C/phase4_arm21s_env_cfg_m23.py $E; md5sum $E
cd $R; S=train/stages
ls checkpoints/m22/
sed -e 's#checkpoints/m20b/model_5033.pt#checkpoints/m22/model_5342.pt#g' \
    -e 's#^STAGE_RUN_NAME="m22"#STAGE_RUN_NAME="m23c"#' -e 's#^export XT_D2_RUN="m22"#export XT_D2_RUN="m23c"#' $S/m22.env > $S/m23c.env
echo '# m23c (4 Dec, drift fix control): m22 recipe continued from m22 @5342 for the same budget, nothing else changed' >> $S/m23c.env
sed -e 's#^STAGE_RUN_NAME="m23c"#STAGE_RUN_NAME="m23"#' -e 's#^export XT_D2_RUN="m23c"#export XT_D2_RUN="m23"#' \
    -e 's#^export XT_B4_JIT_FRAC="0.35"#export XT_B4_JIT_FRAC="0.6"#' -e 's#^export XT_B4_TAU="20,500"#export XT_B4_TAU="60,200"#' $S/m23c.env > $S/m23.env
cat >> $S/m23.env <<'EOF'
# m23 (4 Dec, drift fix step 2, plan collab/235): drift only while sprinting (60 % of envs capable, hold 60-200 ms), 220 mm
# hinge on the in-step closest same-side wheel approach for 200 ms after a delay rise (gate latched > 5 m/s), copy x0.1 on
# drift-sprint rows and rise windows; everything else anchored to m22
export XT_B5_SPRINT="1"
export XT_B5_W="2.0"
export XT_B5_D="0.22"
export XT_B5_WIN="0.2"
EOF
diff $S/m22.env $S/m23c.env || true
diff $S/m23c.env $S/m23.env || true
df -Pm / | tail -1
PYTHONDONTWRITEBYTECODE=1 PYTHON=$PY timeout 900 bash train/run_stage.sh m23 smoke > m23smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m23smoke.log
tr '\r' '\n' < m23smoke.log | grep -a "b4_jit_frac\|b5_\|b1_lag_mismatch\|Traceback\|Error" | tail -12
tail -2 m23smoke.log
rm -rf $(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m23_smoke 2>/dev/null)
