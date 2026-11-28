#!/usr/bin/env bash
# Mars: ChatGPT's stop rule for a CleanScratch pilot, run in its own tmux session so it survives the laptop session.
# At update 100: stop the run (kill its tmux session) if the flat dash speed is below 0.3 x the dash command.
# Usage: cs_watchdog.sh <run_name> <tmux_session>
cd $HOME/claude_stab
RUN=$1; SES=$2; LOG=$RUN.log; OUT=speed/watchdog_$RUN.txt
until grep -q "Learning iteration 100/" $LOG || grep -q "Traceback\|$RUN exit" $LOG; do sleep 20; done
if grep -q Traceback $LOG; then echo "$(date) CRASH" >> $OUT; exit 0; fi
L=$(grep -n "Learning iteration 100/" $LOG | head -1 | cut -d: -f1)
VX=$(tail -n +$L $LOG | head -420 | grep "cs_stats/dash_vx" | head -1 | awk '{print $NF}')
CMD=$(tail -n +$L $LOG | head -420 | grep "cs_stats/dash_cmd" | head -1 | awk '{print $NF}')
if python3 -c "import sys; sys.exit(0 if float('$VX') >= 0.3 * float('$CMD') else 1)"; then
  echo "$(date) update 100: dash_vx $VX of command $CMD -> KEEP RUNNING" >> $OUT
else
  tmux kill-session -t $SES
  echo "$(date) update 100: dash_vx $VX of command $CMD -> STOPPED (stop-at-100 rule)" >> $OUT
fi
