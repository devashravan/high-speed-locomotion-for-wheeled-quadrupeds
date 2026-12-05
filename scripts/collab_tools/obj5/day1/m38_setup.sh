#!/usr/bin/env bash
# m38 (5 Dec, sim2real): self-distillation from m36b @6997 with teacher g04 = m36b + front thighs -0.04 rad gated by
# the forward command (0 below 5.0, full from 6.5 m/s). m36b's recipe otherwise (holds on m26 @6000, drift 35 %),
# code = the m36b patch chain (+ inert patch_m37), LR 1e-5, 300 updates, saves every 50.
set -e
H=$HOME/claude_stab; R=$H/m16p; PY=$HOME/venvs/dhav/bin/python
cd $R
mkdir -p checkpoints/teachers
cp $H/ckpt/pkg_m36b_g04/final.pt checkpoints/teachers/g04_for_m38.pt
[ -f checkpoints/m36b/model_6997.pt ] || cp logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_16-38-30_m36b/model_6997.pt checkpoints/m36b/
md5sum checkpoints/m36b/model_6997.pt checkpoints/teachers/g04_for_m38.pt xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
S=train/stages
grep -v "^#" $S/m36b.env | sed \
    -e "s#^STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/checkpoints/m36b/model_6997.pt\"#" \
    -e "s#^STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"m38\"#" -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"m38\"#" \
    -e "s#^STAGE_ITERS=.*#STAGE_ITERS=300#" -e "s#^export XT_D2_ITERS=.*#export XT_D2_ITERS=\"300\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"300\"#" \
    -e "s#^export XT_D2_LR=.*#export XT_D2_LR=\"1e-5\"#" -e "s#^export XT_B_LR=.*#export XT_B_LR=\"1e-5\"#" \
    -e "s#^export XT_D2_SAVE=.*#export XT_D2_SAVE=\"50\"#" \
    -e "s#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT=\"\${REPO}/checkpoints/teachers/g04_for_m38.pt\"#" > $S/m38.env
grep -n "STAGE_RESUME\|P_JIT\|XT_D2_LR\|STAGE_ITERS\|D2_SAVE\|XT_M37" $S/m38.env || true
tmux new -d -s claude_m38_train "PYTHON=$PY bash train/run_stage.sh m38 > m38.log 2>&1; echo TRAIN_EXIT \$? >> m38.log"
echo launched
