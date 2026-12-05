#!/usr/bin/env bash
# m40 (5 Dec, the team lead: "train m40"): learned student of the f04 teacher. m38's recipe (from m36b @6997, LR 1e-5,
# 300 updates, saves /50) but the copy teacher is ff04 = m36b + front thighs -0.04 rad at EVERY command (not gated).
# Then m40k = m40 + gain-spread rows (20 % of envs: kp x U(1.0, 1.25), kd x U(0.9, 1.2), per-joint +-5 %; perturbed
# rows -> copy x0.1) aimed at the kp x1.2 flips. Code = the m36b patch chain + patch_m37 (left in place by m39_setup).
set -e
H=$HOME/claude_stab; R=$H/m16p; PY=$HOME/venvs/dhav/bin/python
cd $R
cp $H/ckpt/pkg_m36b_ff04/final.pt checkpoints/teachers/ff04_for_m40.pt
md5sum checkpoints/m36b/model_6997.pt checkpoints/teachers/ff04_for_m40.pt xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
S=train/stages
sed -e "s#^STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"m40\"#" -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"m40\"#" \
    -e "s#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT=\"\${REPO}/checkpoints/teachers/ff04_for_m40.pt\"#" $S/m38.env > $S/m40.env
sed -e "s#^STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"m40k\"#" -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"m40k\"#" $S/m40.env > $S/m40k.env
cat >> $S/m40k.env <<EOF
# m40k (5 Dec): m40 + stiffer / damper gain spread on 20 % of envs
export XT_M37_KP="0.2,1.0,1.25,0.9,1.2,0.05"
EOF
grep -n "STAGE_RESUME\|P_JIT\|XT_D2_LR\|STAGE_ITERS\|XT_M37\|RUN_NAME" $S/m40.env $S/m40k.env
PYTHON=$PY timeout 900 bash train/run_stage.sh m40k smoke > m40smoke.log 2>&1; echo "SMOKE_EXIT $?" >> m40smoke.log
tr '\r' '\n' < m40smoke.log | grep -a "INFO\] m37\|Traceback\|Error\|m37_\|SMOKE_EXIT" | tail -8
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*m40k_smoke
grep -q "SMOKE_EXIT 0" m40smoke.log || { echo SMOKE_FAILED; exit 3; }
tmux new -d -s claude_m40_train "PYTHON=$PY bash train/run_stage.sh m40 > m40.log 2>&1; echo TRAIN_EXIT \$? >> m40.log; PYTHON=$PY bash train/run_stage.sh m40k > m40k.log 2>&1; echo TRAIN_EXIT \$? >> m40k.log"
echo m40 launched, m40k queued
