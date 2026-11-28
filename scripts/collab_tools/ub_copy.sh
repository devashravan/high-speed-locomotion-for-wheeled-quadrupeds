#!/usr/bin/env bash
# New machine step 4: stream the workspace from Mars (through this laptop, nothing stored here) into
# ~/soumil_claude/claude_stab on the new machine: code + evaluator + the checkpoints in use. Mars is only read.
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30"
M="ssh $K mars@10.61.0.192"; N="ssh $K narmety_vamshi@10.13.1.162"
R=logs/him_rsl_rl/mjlab/dhav1w/highspeed
LIST='xterra_loco scripts tools tests rith evalhs
  ckpt/pkg_b1d_1076_c70 ckpt/pkg_b1d_1076_c75 ckpt/pkg_a1e_919_c70 ckpt/pkg_ys3_c70 ckpt/pkg_arpit_c4
  ckpt/pkg_2026-11-27_14-20-03_c1p1_1185_c70
  '$R'/2026-11-27_03-08-21_a1e/model_919.pt '$R'/2026-11-27_03-08-21_a1e/params
  '$R'/2026-11-27_05-51-03_b1d/model_1076.pt '$R'/2026-11-27_05-51-03_b1d/model_1076_jit.pt '$R'/2026-11-27_05-51-03_b1d/params
  '$R'/2026-11-27_14-20-03_c1p1/model_1185.pt '$R'/2026-11-27_14-20-03_c1p1/model_1185_jit.pt '$R'/2026-11-27_14-20-03_c1p1/params
  speed/c1s_b1d_1076/F__flat__s0 speed/c1s_b1d_1076/P__cRL__bars__s0'
$M "cd claude_stab && tar czf - --exclude=__pycache__ --exclude='*.pyc' --exclude=.git $(echo $LIST)" \
  | $N 'tar xzf - -C ~/soumil_claude/claude_stab' || { echo COPY_FAIL; exit 1; }
$N 'cd ~/soumil_claude/claude_stab && mkdir -p speed && du -sh . && ls && ls ckpt && ls '$R' && find . -name "*.py" | wc -l'
echo "--- checksums (Mars, then new machine)"
$M "cd claude_stab && md5sum $R/*_b1d/model_1076.pt ckpt/pkg_b1d_1076_c70/model_jit.pt $R/*_c1p1/model_1185.pt xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py rith/scripts/eval_scenario_dhav1w.py"
$N "cd ~/soumil_claude/claude_stab && md5sum $R/*_b1d/model_1076.pt ckpt/pkg_b1d_1076_c70/model_jit.pt $R/*_c1p1/model_1185.pt xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py rith/scripts/eval_scenario_dhav1w.py"
echo COPY_DONE
