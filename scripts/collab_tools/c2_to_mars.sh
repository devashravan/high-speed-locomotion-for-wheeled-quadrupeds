#!/usr/bin/env bash
# The C2 run on ub was terminated from outside at update 1238. Screen its saved checkpoints on MARS (CPU only):
# stream the run dir ub -> Mars through this laptop, build the wrapped teacher there, run c2_watch.sh with 18 jobs.
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30"
M="ssh $K mars@10.61.0.192"; N="ssh $K narmety_vamshi@10.13.1.162"
R=logs/him_rsl_rl/mjlab/dhav1w/highspeed
D=$($N "cd ~/soumil_claude/claude_stab && ls -d $R/*_c2a | tail -1"); echo "run dir on ub: $D"
$N "cd ~/soumil_claude/claude_stab && tar czf - $D c2a.log" | $M 'tar xzf - -C ~/claude_stab' || { echo COPY_FAIL; exit 1; }
cd "D:/inter iit/collab/tools"
XT_HOST=mars bash push_tools.sh c2_watch.sh ow_sum.py offset_wrap.py patch_objc2.py > /dev/null
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab; ls '$D' | grep -c model_; P=ckpt/ow_p1185_FX7g0.5; mkdir -p $P; rm -rf $P/params; cp -r ckpt/pkg_2026-11-27_14-20-03_c1p1_1185_c70/params $P/; ~/venvs/dhav/bin/python -W ignore tools/offset_wrap.py ckpt/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt $P/model_jit.pt FX7 0.5 | tail -1; echo evals $(pgrep -fc eval_scenario); tmux kill-session -t claude_c2w 2>/dev/null; tmux new -d -s claude_c2w "XT_JOBS=18 bash tools/c2_watch.sh c2a"; sleep 2; tmux ls | grep claude_c2w'
for i in $(seq 1 120); do
  XT_HOST=mars bash mars_cmd.sh 'grep -q "C2_WATCH_DONE\|C2_WATCH_FAIL" claude_stab/speed/c2_c2a.txt 2>/dev/null' && break
  sleep 30
done
XT_HOST=mars bash mars_cmd.sh 'cat claude_stab/speed/c2_c2a.txt' > c2_results.txt 2>&1
grep -c . c2_results.txt; tail -2 c2_results.txt
