#!/usr/bin/env bash
# Robust3 x0.85 (r2) 100 m dash at cap 7.0 (only lin_vel_x cap changed), apples-to-apples with the R3D0 clone.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
P=ckpt/pkg_r3m_r2_c70; mkdir -p $P; rm -rf $P/params; cp -r ckpt/pkg_r3m_r2/params $P/; cp ckpt/pkg_r3m_r2/model_jit.pt $P/
sed -i '331s/- 7.5/- 7.0/' $P/params/deploy.yaml
sed -n 329,331p $P/params/deploy.yaml > speed/r2c70.txt
$PY tools/s0_eval.py speed/r2c70 r2c70=$PWD/$P/model_jit.pt >> speed/r2c70.txt 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/r2c70 r2c70 >> speed/r2c70.txt 2>&1
echo R2C70_DONE >> speed/r2c70.txt
