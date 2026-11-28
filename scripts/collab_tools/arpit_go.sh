#!/usr/bin/env bash
cd $HOME/claude_stab
df -h ~ | tail -1
bash tools/teacher_test.sh arpit_c6 $PWD/ckpt/pkg_arpit_c6/model_jit.pt
