#!/usr/bin/env bash
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
for L in b2a_1080 b2a_1145; do for lat in 0 30; do $PY tools/sham_push.py speed/b2_ft $L $lat; done; done
for L in umang arpit b919c7; do $PY tools/sham_push.py speed/b1_delay $L 0; done
