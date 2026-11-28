#!/usr/bin/env bash
# Turn-in-place gate on the limit-fixed sprint-line models vs YS3-620 (26 Nov). -> speed/yaw_cand.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
$PY tools/yaw_gate.py speed/yaw_cand \
  ys3_620=$C/pkg_ys3_620_c60/model_620_jit.pt clone718=$C/pkg_r3d0b_718_c70/model_jit.pt \
  tqwa750=$C/pkg_tqwa_750_c70/model_jit.pt rtpd960=$C/pkg_rtpd_960_c70/model_jit.pt \
  tqh1_925=$C/pkg_tqh1_925_c70/model_jit.pt tqf769=$C/pkg_tqf_769_c70/model_jit.pt > speed/yaw_cand.txt 2>&1
echo YAW_DONE >> speed/yaw_cand.txt
cat speed/yaw_cand.txt
