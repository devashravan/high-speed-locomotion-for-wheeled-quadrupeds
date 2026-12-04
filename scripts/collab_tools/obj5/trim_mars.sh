#!/usr/bin/env bash
# Laptop: 12-seed Mars screen of the trim teachers (gap / speed / failures; the motor rules come from the laptop logs):
# xrt10, r10w85, r10w90t27, r10w85t27; cells dash0, push, brake, blocks10 at W 35 / 34 / 33; 10 jobs (m30 training runs).
# The m30 eval chain is re-queued to start after this screen (RAM).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for a in xrt10 r10w85 r10w90t27 r10w85t27; do
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$a"
  scp -q -i "$K" pk/$a/final.pt pk/$a/deploy.yaml $M:claude_stab/ckpt/pkg_$a/
done
cat > /tmp/trim_run.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=10 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > trim.log
Z5_CELLS=dash0,push,brake,blocks10 $PY -W ignore zero5.py run tr_xrt10=$H/ckpt/pkg_xrt10 tr_w85=$H/ckpt/pkg_r10w85 tr_w90t27=$H/ckpt/pkg_r10w90t27 tr_w85t27=$H/ckpt/pkg_r10w85t27 0-11 35,34,33 >> trim.log 2>&1
echo TRIM_EXIT >> trim.log
EOF
scp -q -i "$K" /tmp/trim_run.sh $M:claude_stab/obj5/trim_run.sh
ssh -i "$K" $M "grep -q start claude_stab/obj5/m30_eval.log 2>/dev/null && echo M30EVAL_ALREADY_RUNNING; tmux kill-session -t claude_m30eval; tmux new -d -s claude_m30eval 'until grep -q TRIM_EXIT \$HOME/claude_stab/obj5/trim.log 2>/dev/null; do sleep 30; done; bash \$HOME/claude_stab/obj5/m30_eval.sh'; tmux new -d -s claude_trim 'bash \$HOME/claude_stab/obj5/trim_run.sh'; sleep 2; tmux ls | grep claude"
