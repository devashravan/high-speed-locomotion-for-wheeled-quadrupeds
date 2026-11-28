#!/usr/bin/env bash
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
ls ckpt/pkg_a1e_919_c70/model_jit.pt ckpt/pkg_a1d_820_c70/model_jit.pt || exit 1
echo "size of one earlier battery folder:"; du -sh speed/deva_sweep/a3c8g_n0_measured 2>/dev/null
ls speed/gate_final_*.txt | tr '\n' ' '; echo
free -g | sed -n 2p; df -h / | tail -1
tmux kill-session -t claude_gate 2>/dev/null
tmux new -d -s claude_gate "bash tools/best_pick.sh"
sleep 2; tmux ls | grep claude
