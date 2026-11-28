#!/usr/bin/env bash
# Objective A1 launch (Mars): apply the Codex-111 fixes, re-check parity, 2-update smoke on 1024 envs; if clean, the full
# run (60 updates, 4096 envs) in tmux claude_a1 and the checkpoint watcher in tmux claude_a1w.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
$PY tools/patch_obja1b.py $PWD/xterra_loco/mjlab
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=-1 $PY tools/kg_parity.py $C/pkg_ys3_c70/model_jit.pt $C/pkg_y4_s15/model_jit.pt \
  0.05,0.15,0.30,0.02,15 0.03,-0.08,0,0 5.0,6.0 2>&1 | tail -2
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
timeout 900 bash tools/a1_run.sh 2 1024 a1smoke
if grep -q Traceback a1smoke.log; then grep -m1 -A25 Traceback a1smoke.log; echo SMOKE_FAILED; exit 1; fi
grep -E "kg_|a1smoke exit" a1smoke.log | tail -8
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1smoke
rm -f speed/a1_a1.txt speed/a1_a1_done.txt
tmux new -d -s claude_a1 "bash tools/a1_run.sh 60 4096 a1"
sleep 2
tmux new -d -s claude_a1w "bash tools/a1_watch.sh a1"
tmux ls | grep claude_a1
echo LAUNCHED
