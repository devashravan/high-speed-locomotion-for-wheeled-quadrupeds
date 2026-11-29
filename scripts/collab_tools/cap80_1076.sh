#!/usr/bin/env bash
# 125 (27 Nov, the team lead "don't hard limit at 6"): does b1d_1076 run faster if the declared forward limit is raised?
# Eval-only copies of pkg_b1d_1076_c70 with deploy.yaml lin_vel_x max 7.5 / 8.0 (nothing else changed), plus c70,
# flat 100 m dash, s0_eval seeds, peak per seed -> speed/cap80_1076.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; LOG=speed/cap80_1076.txt; : > $LOG
A="b1076_c70=$C/pkg_b1d_1076_c70/model_jit.pt"
for cap in 7.5 8.0; do
  T=$(echo $cap | tr -d .); P=$C/pkg_b1d_1076_c$T; mkdir -p $P; rm -rf $P/params
  cp -r $C/pkg_b1d_1076_c70/params $P/; cp $C/pkg_b1d_1076_c70/model_jit.pt $P/
  sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 7.0$/- $cap/" $P/params/deploy.yaml
  grep -A2 "lin_vel_x:" $P/params/deploy.yaml | tr '\n' ' ' >> $LOG; echo " <- $P" >> $LOG
  A="$A b1076_c$T=$P/model_jit.pt"
done
rm -rf speed/cap80_1076
$PY tools/s0_eval.py speed/cap80_1076 $A >> $LOG 2>&1
$PY tools/peak_seeds.py speed/cap80_1076 b1076_c70 b1076_c75 b1076_c80 >> $LOG 2>&1
echo CAP80_DONE >> $LOG
