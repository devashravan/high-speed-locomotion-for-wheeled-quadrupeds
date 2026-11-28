#!/usr/bin/env bash
# C1: copy the Mars training sources the C1 patch touches to collab/mars_src (read-only reference) and diff vs own-fast
cd "D:/inter iit/collab"; mkdir -p mars_src/dhav1w mars_src/mdp mars_src/rith
R=claude_stab/xterra_loco/mjlab/tasks/velocity
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
for f in __init__.py phase4_arm8_env_cfg.py phase4_arm10_env_cfg.py phase4_arm11_env_cfg.py phase4_arm12_env_cfg.py \
         phase4_arm15_env_cfg.py phase4_arm20a_env_cfg.py phase4_arm20g_env_cfg.py phase4_arm21_env_cfg.py \
         phase4_arm21y_env_cfg.py phase4_arm21s_env_cfg.py phase2_env_cfg.py phase3_env_cfg.py; do
  scp -q $K mars@10.61.0.192:$R/config/dhav1w/$f mars_src/dhav1w/ || echo "miss $f"
done
for f in commands.py curriculums.py deploy_payload.py terminations.py; do
  scp -q $K mars@10.61.0.192:$R/mdp/$f mars_src/mdp/ || echo "miss mdp/$f"
done
scp -q $K mars@10.61.0.192:claude_stab/rith/scripts/eval_scenario_dhav1w.py mars_src/rith/
scp -q $K mars@10.61.0.192:claude_stab/xterra_loco/mjlab/rl/joint_bc.py mars_src/
L="D:/inter iit/own-fast/xterra_loco/mjlab/tasks/velocity"
for f in mars_src/dhav1w/*.py; do b=$(basename $f); cmp -s $f "$L/config/dhav1w/$b" || echo "differs: dhav1w/$b"; done
for f in mars_src/mdp/*.py; do b=$(basename $f); cmp -s $f "$L/mdp/$b" || echo "differs: mdp/$b"; done
echo FETCH_DONE
