#!/usr/bin/env bash
# Teammate B's model declares a forward limit of 0.5 m/s in deploy.yaml (curriculum start value). Eval-only copies with the
# forward limit at 4 / 5 / 6 / 7 m/s, 100 m dash, 6 seeds, to find what it actually reaches.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
A=""
for cap in 4 5 6 7; do
  P=$C/pkg_arpit_c$cap; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_arpit_8800/params $P/; cp $C/pkg_arpit_8800/model_jit.pt $P/
  sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 0.5/- $cap.0/" $P/params/deploy.yaml
  grep -A2 "lin_vel_x:" $P/params/deploy.yaml | tr '\n' ' '; echo
  A="$A arpit_c$cap=$P/model_jit.pt"
done
rm -rf speed/ar_caps
$PY tools/s0_eval.py speed/ar_caps $A 2>&1 | tail -6
$PY tools/peak_seeds.py speed/ar_caps arpit_c4 arpit_c5 arpit_c6 arpit_c7
