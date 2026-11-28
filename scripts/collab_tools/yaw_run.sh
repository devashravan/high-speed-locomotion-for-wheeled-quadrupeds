#!/usr/bin/env bash
# In-place yaw comparison (26 Nov): W3B and candidate teachers at (0, 0, +-1), default and 1.5 friction. -> speed/yaw_inplace.txt
cd $HOME/claude_stab; C=$HOME/claude_stab/ckpt
PYTHONPATH=$HOME/claude_stab $HOME/venvs/dhav/bin/python tools/yaw_inplace.py speed/yaw_inplace \
  w3b=$C/pkg_w3b_587_c60/model_587_jit.pt a20g395=$C/pkg_a20g_c55/model_395_jit.pt robust3=$C/pkg_robust3/model_1000_jit.pt \
  stab2_250=$C/pkg_stab2_250_cap6/model_250_jit.pt night56=$C/pkg_night56_500_cap6/model_500_jit.pt \
  p3_100=$C/pkg_p3_100/model_100_jit.pt arm9=$C/pkg_arm9_450_cap6/model_450_jit.pt > speed/yaw_inplace.txt 2>&1
echo YAW_DONE >> speed/yaw_inplace.txt
