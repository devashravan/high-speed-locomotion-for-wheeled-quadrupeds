#!/usr/bin/env bash
# Mars (4 Dec night): stop m31 (failed its +100 gap gate; Codex 251), smoke m32, and launch it if the smoke is clean.
cd ~/claude_stab
tmux kill-session -t claude_m31eval 2>/dev/null
tmux kill-session -t claude_m31 2>/dev/null
sleep 5
pkill -f "run_stage.sh m31" ; pkill -f "STAGE_RUN_NAME=m31" ; sleep 3
echo "m31 stopped at: $(tr '\r' '\n' < m16p/m31.log | grep -a 'Learning iteration' | tail -1)"
echo "TRAIN_EXIT stopped-by-claude (m31 failed the +100 gap gate)" >> m16p/m31.log
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
GAP='0.288,0.279,0.254,0.210,0.218,0.02,2.0'; HF='0.90,27,0.10,0.03,30,0.5'
bash obj5/m32_setup.sh smoke checkpoints/m26/model_6000.pt $HOME/claude_stab/obj5/pk/rt03/final.pt "$GAP" 400 "$HF" 2>&1 | tail -24 > obj5/m32_smoke.txt
cat obj5/m32_smoke.txt
if grep -q "SMOKE_EXIT 0" m16p/m32smoke.log && ! grep -a -q "Traceback" m16p/m32smoke.log; then
  bash obj5/m32_setup.sh go checkpoints/m26/model_6000.pt $HOME/claude_stab/obj5/pk/rt03/final.pt "$GAP" 400 "$HF" 2>&1 | tail -2
  tmux new -d -s claude_m32c100 "bash $HOME/claude_stab/obj5/m32_check100.sh"
  tmux new -d -s claude_m32eval "bash $HOME/claude_stab/obj5/m32_eval.sh"
  sleep 60; tmux ls | grep claude
  tail -c 3000 m16p/m32.log | tr '\r' '\n' | grep -a 'Learning iteration\|ETA\|Error\|Traceback' | tail -3
else
  echo "SMOKE NOT CLEAN - m32 not launched"
fi
