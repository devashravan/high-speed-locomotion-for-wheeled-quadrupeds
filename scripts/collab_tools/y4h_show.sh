#!/usr/bin/env bash
cd $HOME/claude_stab
grep -E "^(A|F|S)[0-9a-e]" speed/y4_step1h.txt | grep -v guard | cut -c1-112
tail -2 speed/y4_step1h.txt
