#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "YS3_W0_DONE|Traceback" speed/ys3_w0.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_ys3w0 2>/dev/null || break
done
cat speed/ys3_w0.txt
