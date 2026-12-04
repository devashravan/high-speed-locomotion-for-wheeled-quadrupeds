#!/usr/bin/env bash
# Mars (4 Dec night; Codex 252): stop m32 (keep its checkpoints), smoke m33 (= m32 + XT_W9_WB), launch it if clean.
cd ~/claude_stab
tmux kill-session -t claude_m32eval 2>/dev/null
tmux kill-session -t claude_m32 2>/dev/null
sleep 5
P1="run_stage.sh m32"; pkill -f "$P1"; sleep 3
echo "m32 stopped at: $(tr '\r' '\n' < m16p/m32.log | grep -a 'Learning iteration' | tail -1)"
echo "TRAIN_EXIT stopped-by-claude (Codex 252: restart as m33 with the wheel hinge)" >> m16p/m32.log
ls m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m32/ | grep -o "model_[0-9]*_jit.pt" | tr '\n' ' '; echo
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
GAP='0.288,0.279,0.254,0.210,0.218,0.02,2.0'; HF='0.90,27,0.10,0.03,30,0.5'; WB='0.88,0.80,30,2.0'
bash obj5/m33_setup.sh smoke checkpoints/m26/model_6000.pt $HOME/claude_stab/obj5/pk/rt03/final.pt "$GAP" 400 "$HF" "$WB" 2>&1 | tail -24 > obj5/m33_smoke.txt
cat obj5/m33_smoke.txt
tr '\r' '\n' < m16p/m33smoke.log | grep -a "w9_alpha\|w9_on_frac\|w9_excess" | tail -6
if grep -q "SMOKE_EXIT 0" m16p/m33smoke.log && ! grep -a -q "Traceback" m16p/m33smoke.log; then
  bash obj5/m33_setup.sh go checkpoints/m26/model_6000.pt $HOME/claude_stab/obj5/pk/rt03/final.pt "$GAP" 400 "$HF" "$WB" 2>&1 | tail -2
  tmux new -d -s claude_m33c100 "bash $HOME/claude_stab/obj5/m33_check100.sh"
  tmux new -d -s claude_m33eval "bash $HOME/claude_stab/obj5/m33_eval.sh"
  sleep 60; tmux ls | grep claude
  tail -c 3000 m16p/m33.log | tr '\r' '\n' | grep -a 'Learning iteration\|ETA\|Error\|Traceback' | tail -3
else
  echo "SMOKE NOT CLEAN - m33 not launched"
fi
