#!/usr/bin/env bash
# Mars: ONE queue for all my CPU evaluation jobs, so that they never pile up next to the training again
# (24 Nov 04:19: Mars stopped answering while five of my independent queues ran 50-60 evaluator processes).
# Runs the lines of ~/claude_stab/cpuq.txt one after the other, each line a shell command run from ~/claude_stab;
# a line is taken off the file when it starts. Add work with:  echo '<command>' >> ~/claude_stab/cpuq.txt
# Before each job it waits until the 1-minute load is below CPUQ_MAXLOAD (default 14 of 28 cores) and free
# memory is above CPUQ_MINFREE_GB (default 8). Every job must keep its own parallelism at or below 12.
# Start once:  tmux new-session -d -s claude_cpuq "bash ~/claude_stab/tools/cpuq.sh"      Stop: touch ~/claude_stab/STOP_cpuq
H=$HOME/claude_stab; cd $H; Q=$H/cpuq.txt; LOG=$H/speed/cpuq.log; touch $Q
MAXLOAD=${CPUQ_MAXLOAD:-14}; MINFREE=${CPUQ_MINFREE_GB:-8}
while [ ! -f $H/STOP_cpuq ]; do
  line=$(head -n 1 $Q)
  if [ -z "$line" ]; then sleep 15; continue; fi
  while true; do
    load=$(cut -d" " -f1 /proc/loadavg); free=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)
    if awk -v l="$load" -v m="$MAXLOAD" 'BEGIN{exit !(l < m)}' && [ "$free" -ge "$MINFREE" ]; then break; fi
    [ -f $H/STOP_cpuq ] && exit 0
    sleep 20
  done
  sed -i 1d $Q
  echo "$(date +%H:%M:%S) START (load $load, free ${free} GB): $line" >> $LOG
  bash -c "$line" >> $LOG 2>&1
  echo "$(date +%H:%M:%S) END rc=$?: $line" >> $LOG
done
