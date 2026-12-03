#!/usr/bin/env bash
# Training machine (4 Dec): install the m23b env patch (options off by default), build m23b, smoke-test it, then queue:
# after m23 finishes -> train m23b -> evaluate m23 and m23b vs m22 (replay, timing sweep, 36 paired dashes).
set -e
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; C=~/claude_stab/obj4
cd $R/xterra_loco/mjlab
E=tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
cp $E $E.pre_m23b; cp $C/phase4_arm21s_env_cfg_m23b.py $E; md5sum $E
cd $R; S=train/stages
sed -e 's#^STAGE_RUN_NAME="m23"#STAGE_RUN_NAME="m23b"#' -e 's#^export XT_D2_RUN="m23"#export XT_D2_RUN="m23b"#' \
    -e 's#^export XT_B4_JIT_FRAC="0.6"#export XT_B4_JIT_FRAC="0.8"#' $S/m23.env > $S/m23b.env
cat >> $S/m23b.env <<'EOF'
# m23b (4 Dec, drift fix, Codex 233 #2 phase-targeted exposure): m23's training rarely put a delay rise at top speed (sprint
# rows average ~4 m/s); here drift-capable envs (80 %) moving faster than 6 m/s get scripted jumps 5 -> 20 ms held 0.2 s every
# 1-2 s, each opening the 220 mm hinge window; everything else anchored to m22
export XT_B5_JUMP="1,4,0.2,1.0,2.0"
export XT_B5_VMIN="6.0"
EOF
diff $S/m23.env $S/m23b.env || true
PYTHON=$PY timeout 900 bash train/run_stage.sh m23b smoke > m23bsmoke.log 2>&1; echo "SMOKE_EXIT $?" >> m23bsmoke.log
tr '\r' '\n' < m23bsmoke.log | grep -a "b4_jit_frac\|b5_\|b1_lag_mismatch\|Traceback\|Error" | tail -8
tail -1 m23bsmoke.log
rm -rf $(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m23b_smoke 2>/dev/null)
df -Pm / | tail -1
