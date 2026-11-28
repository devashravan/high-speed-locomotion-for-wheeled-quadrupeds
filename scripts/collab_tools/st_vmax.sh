#!/usr/bin/env bash
# Engage-speed threshold test (26 Nov): teacher st3 with vmax 0.5 / 0.7 on the transition cases; parity check.
cd $HOME/claude_stab; C=$PWD/ckpt; PY=$HOME/venvs/dhav/bin/python
for vm in 0.5 0.7; do
  T=$(echo $vm | tr -d .); P=$C/pkg_st3v$T; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c60/params $P/
  $PY tools/turn_teacher.py $C/pkg_w3b_587_c60/model_587_jit.pt $P/model_jit.pt 0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0 $vm > /dev/null
done
$PY tools/yaw_trans.py speed/yaw_trans st3v05=$C/pkg_st3v05/model_jit.pt st3v07=$C/pkg_st3v07/model_jit.pt 2>&1 | grep -v failed
PYTHONPATH=$PWD XT_STAGE=5 $PY tools/st_parity.py ckpt/pkg_w3b_587_c60/model_587_jit.pt "0.4,1.0,0.06,1.5,1.0,1.0,1.3,1.0" 1000 2>&1 | tail -1
