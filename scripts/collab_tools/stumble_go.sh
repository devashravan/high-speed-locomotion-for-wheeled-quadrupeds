#!/usr/bin/env bash
cd $HOME/claude_stab
$HOME/venvs/dhav/bin/python tools/stumble.py a1_679 $PWD/ckpt/pkg_a1_679_c70/model_jit.pt 4 0.8
