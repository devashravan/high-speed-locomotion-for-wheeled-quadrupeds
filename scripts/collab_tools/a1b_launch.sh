#!/usr/bin/env bash
# Objective A1b launch (Mars): sample weighting patch, 2-update smoke, then 120 updates on 4096 envs with weight 5 on the
# wrapper-changed samples (beta 1.0 x10, 0.5 x15, 0.25 x15, 0 x80), from YS3-620. tmux claude_a1b + watcher claude_a1bw.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
$PY tools/patch_obja1c.py $PWD/xterra_loco/mjlab
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
export XT_KG_WCHG=5 XT_W2A_BETA="1.0:10,0.5:15,0.25:15,0:80"
timeout 900 bash tools/a1_run.sh 2 1024 a1smoke
if grep -q Traceback a1smoke.log; then grep -m1 -A25 Traceback a1smoke.log; echo SMOKE_FAILED; exit 1; fi
grep -E "kg_|a1smoke exit" a1smoke.log | tail -8
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1smoke
rm -f speed/a1_a1b.txt speed/a1_a1b_done.txt
rm -f speed/a1_a1c.txt speed/a1_a1c_done.txt
# a1b = weight 5; then a1c = the same 120-update schedule with weight 1 (Codex 112: isolates weighting from run length)
tmux new -d -s claude_a1b "XT_KG_WCHG=5 XT_W2A_BETA=1.0:10,0.5:15,0.25:15,0:80 bash tools/a1_run.sh 120 4096 a1b; XT_KG_WCHG=1 XT_W2A_BETA=1.0:10,0.5:15,0.25:15,0:80 bash tools/a1_run.sh 120 4096 a1c"
sleep 2
tmux new -d -s claude_a1bw "bash tools/a1_watch.sh a1b; bash tools/a1_watch.sh a1c"
tmux ls | grep claude_a1b
echo LAUNCHED
