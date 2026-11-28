#!/usr/bin/env bash
# Mars queue after LaunchFastW10: stride weights x4, the dense arm, x10, the dense arm on the Stab2 base, then the
# critic warm-up test. One GPU, one run at a time.
H=$HOME/claude_stab; cd $H
# LaunchFastW10 was started by the chain this queue replaces: end its report-only watcher once label 174 is judged
( for i in $(seq 1 120); do [ -f $H/speed/chk_launchfastw10_174.done ] && break; sleep 30; done; touch $H/STOP_watch_launchfastw10 ) &
while tmux has-session -t claude_launchfastw10 2>/dev/null; do sleep 15; done
bash $H/tools/run_gait_chain.sh GaitFastX4:fast GaitDenseFast:fast GaitFastX10:fast GaitDenseStab2:stab2 > $H/gchain5.log 2>&1 &
CH=$!
for n in gaitfastx4 gaitdensefast gaitfastx10 gaitdensestab2; do
  until tmux has-session -t claude_$n 2>/dev/null || [ -f $H/$n.log ]; do sleep 15; done
  while tmux has-session -t claude_$n 2>/dev/null; do sleep 15; done
done
bash $H/tools/run_task.sh MeasFastF25 measfastf25 75
bash $H/tools/run_task.sh MeasFastF100 measfastf100 150
wait $CH
