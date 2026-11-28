#!/usr/bin/env bash
# Local helper: run the given argument string on the NEW machine (ub, 10.13.1.162, account narmety_vamshi) with
# HOME set to the work folder ~/soumil_claude, so every Mars script ($HOME/claude_stab, ~/venvs/dhav, caches, tmux)
# stays inside that folder. tmux uses its own server (TMUX_TMPDIR inside the folder), separate from the account's.
exec ssh -i ~/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30 narmety_vamshi@10.13.1.162 \
  'export XT_REAL_HOME=$HOME; export HOME=$HOME/soumil_claude; export TMUX_TMPDIR=$HOME/.tmux; export PATH=$HOME/bin:$PATH; cd $HOME || exit 9; '"$*"
