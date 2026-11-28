#!/usr/bin/env bash
# Joint headroom audit (26 Nov): TQS5 @875 (best 6.3+ candidate), the R3D0b clone @718, Robust3 x0.85 and YS3-620 at
# fixed 6.0 / 6.5 / 7.0 m/s, 2 seeds each, judge evaluator, measured legs -> speed/joint_audit.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
$PY tools/joint_audit.py speed/joint_audit 6.0,6.5,7.0 tqs5_875=$C/pkg_tqs5_875_c70/model_jit.pt \
  clone718=$C/pkg_r3d0b_718_c70/model_jit.pt r2=$C/pkg_r3m_r2_c70/model_jit.pt ys3=$C/pkg_ys3_c70/model_jit.pt \
  > speed/joint_audit.txt 2>&1
echo JA_DONE >> speed/joint_audit.txt
