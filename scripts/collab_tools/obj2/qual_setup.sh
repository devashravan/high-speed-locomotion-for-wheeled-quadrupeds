#!/usr/bin/env bash
# Training machine: packages for qualify_smooth.sh, then launch it in tmux claude_qual. Removes only my own old
# packages (m18t / m18u copies are in the laptop tars; slope wrappers are rebuilt from their specs).
set -e
cd ~/claude_stab/ckpt
rm -rf pkg_m18t_4724 pkg_m18u_4600 pkg_m18u_4724 pkg_q_slopeA pkg_q_slopeAc pkg_q_slopeAhc pkg_q_slopeAs15c pkg_q_slopeH
mkdir -p pkg_q_m18v pkg_q_sm0607
cp pkg_m18v_4724/final.pt pkg_q_m18v/model_jit.pt; cp pkg_m18v_4724/deploy.yaml pkg_q_m18v/
mv ../smooth_opt/final.pt pkg_q_sm0607/model_jit.pt; cp pkg_m18v_4724/deploy.yaml pkg_q_sm0607/
md5sum pkg_q_m18v/model_jit.pt pkg_q_sm0607/model_jit.pt
df -Pm / | tail -1
cd ..
tmux new -d -s claude_qual "bash smooth_opt/qualify_smooth.sh; echo QS_EXIT >> smooth_opt/qual_smooth.txt"
sleep 30
ps aux | grep -c "[e]val_scenario"
