#!/usr/bin/env bash
# Mars: find the a1e_919 package, then run c_par.sh on a1e_919 and arpit_8800 one after the other in tmux claude_cpar.
cd $HOME/claude_stab
tmux kill-session -t claude_cpar 2>/dev/null; sleep 2; pkill -u mars -f "cdiag_a1e_919" ; sleep 2; rm -rf speed/cdiag_a1e_919
J919=ckpt/pkg_a1e_919_c70/model_jit.pt; ls -l $J919 ckpt/pkg_arpit_8800/model_jit.pt
tmux new-session -d -s claude_cpar "bash tools/c_par.sh a1e_919 $J919 18 > speed/cpar_919.log 2>&1; bash tools/c_par.sh arpit_8800 ckpt/pkg_arpit_8800/model_jit.pt 18 > speed/cpar_arpit.log 2>&1"
sleep 15; ps aux | grep -c [e]val_scenario
