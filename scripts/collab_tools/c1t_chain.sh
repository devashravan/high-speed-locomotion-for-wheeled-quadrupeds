#!/usr/bin/env bash
# Mars: corner trial A (train 110 updates + c1p_watch screen), then trial B the same way. One at a time.
cd $HOME/claude_stab
for mode in trialA trialB; do
  bash tools/c1_go.sh $mode || { echo "C1T_CHAIN_FAIL $mode"; exit 1; }
  sleep 20
  while tmux has-session -t =claude_c1 2>/dev/null; do sleep 30; done
  echo "C1T_CHAIN_DONE $mode $(date +%H:%M)"
done
echo C1T_CHAIN_ALL_DONE
