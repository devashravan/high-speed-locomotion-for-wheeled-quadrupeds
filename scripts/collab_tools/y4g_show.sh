#!/usr/bin/env bash
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
date +%H:%M; tmux ls 2>/dev/null | grep claude_y4g; ls speed/y4g_stops 2>/dev/null | wc -l
ls speed/y4g_stops/*/metrics.json 2>/dev/null | wc -l
sed -n '/stop check/,$p' speed/y4_step1g.txt
