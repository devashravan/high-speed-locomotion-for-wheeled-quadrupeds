#!/usr/bin/env bash
# Mars side: run tools/s1_stride.py (stride-phase stance) for e6 @2000, d2g @1528 and a1e_919 once no other evaluator
# batch of mine is running. Out: speed/s1_stride.txt   (tmux claude_s1)
H=$HOME/claude_stab; cd $H
while tmux has-session -t =claude_ps 2>/dev/null || pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 10; done
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "S1_FAIL disk low" > speed/s1_stride.txt; exit 1; }
rm -rf speed/s1
$HOME/venvs/dhav/bin/python -W ignore tools/s1_stride.py speed/s1 e6_2000=$H/ckpt/pkg_e6_2000_c70/model_jit.pt \
  d2g_1528=$H/ckpt/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt a1e_919=$H/ckpt/pkg_a1e_919_c70/model_jit.pt \
  > speed/s1_stride.txt 2>&1
rm -rf speed/s1
