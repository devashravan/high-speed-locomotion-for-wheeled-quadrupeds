#!/usr/bin/env bash
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
ls -d speed/ys3_w0_ja/*/ | head -8
$PY tools/knee_phase.py "speed/ys3_w0_ja/*" 2>&1 | head -40
