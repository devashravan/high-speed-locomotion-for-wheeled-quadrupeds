#!/usr/bin/env bash
# Arm21S1 smoke (26 Nov): 14 updates on 1024 envs (10 critic warm-up + 4 masked PPO), then the key diagnostics.
cd $HOME/claude_stab
nvidia-smi --query-gpu=memory.used --format=csv,noheader
timeout 900 bash tools/s1rl_run.sh 14 1024 s1smoke
grep -m3 -A14 "Traceback" s1smoke.log | head -40
grep -E "s_stats/|s_ppo_frac|s_adv_nonsprint|jbc_grad_ratio|jbc_rmse_non|Learning iteration" s1smoke.log | tail -24
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s1smoke
