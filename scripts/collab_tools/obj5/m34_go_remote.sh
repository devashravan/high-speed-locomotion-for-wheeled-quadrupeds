#!/usr/bin/env bash
# Mars (4 Dec night): stop m33 (W28 collapse: the W-relative wheel bound starved the low-W stride), check the rt3x teacher
# on the GPU, smoke m34 (resume m32 @6100), launch it if clean.
cd ~/claude_stab
tmux kill-session -t claude_m33eval 2>/dev/null
tmux kill-session -t claude_m33 2>/dev/null
sleep 5
P1="run_stage.sh m33"; pkill -f "$P1"; sleep 3
echo "m33 stopped at: $(tr '\r' '\n' < m16p/m33.log | grep -a 'Learning iteration' | tail -1)"
echo "TRAIN_EXIT stopped-by-claude (W28 collapse at +100)" >> m16p/m33.log
L=$(ls -d m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m32 | tail -1)
mkdir -p m16p/checkpoints/m32
cp $L/model_6100.pt m16p/checkpoints/m32/model_6100.pt
md5sum m16p/checkpoints/m32/model_6100.pt
cd obj5; CUDA_VISIBLE_DEVICES=0 ~/venvs/dhav/bin/python -W ignore jit_parity.py pk/rt3x/final.pt rt3x cuda 2>&1 | tail -2; cd ..
GAP='0.288,0.279,0.254,0.210,0.218,0.02,2.0'; HF='0.90,27,0.12,0.03,30,0.5,0.08'; WB='0.90,0.85,30,2.0,31'; FX='1.0,2.0,0.8'
bash obj5/m34_setup.sh smoke checkpoints/m32/model_6100.pt $HOME/claude_stab/obj5/pk/rt3x/final.pt "$GAP" 300 "$HF" "$WB" "$FX" 2>&1 | tail -26 > obj5/m34_smoke.txt
cat obj5/m34_smoke.txt
tr '\r' '\n' < m16p/m34smoke.log | grep -a "INFO\] m34\|w9_alpha\|w9_on_frac\|m34_fext_over_share" | tail -6
if grep -q "SMOKE_EXIT 0" m16p/m34smoke.log && ! grep -a -q "Traceback" m16p/m34smoke.log; then
  bash obj5/m34_setup.sh go checkpoints/m32/model_6100.pt $HOME/claude_stab/obj5/pk/rt3x/final.pt "$GAP" 300 "$HF" "$WB" "$FX" 2>&1 | tail -2
  tmux new -d -s claude_m34c100 "bash $HOME/claude_stab/obj5/m34_check100.sh"
  tmux new -d -s claude_m34eval "bash $HOME/claude_stab/obj5/m34_eval.sh"
  sleep 60; tmux ls | grep claude
  tail -c 3000 m16p/m34.log | tr '\r' '\n' | grep -a 'Learning iteration\|ETA\|Error\|Traceback' | tail -3
else
  echo "SMOKE NOT CLEAN - m34 not launched"
fi
