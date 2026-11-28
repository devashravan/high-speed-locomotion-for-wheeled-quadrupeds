#!/usr/bin/env bash
# Air time of the R3D1 flight-ceiling run (and the H2 / R3D0 neighbours) next to the candidates.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
$PY tools/air_run.py r3d1_725=$C/pkg_r3d1_725_c70/model_jit.pt r3d1_775=$C/pkg_r3d1_775_c70/model_jit.pt \
  r3d1_825=$C/pkg_r3d1_825_c70/model_jit.pt tqh2_950=$C/pkg_tqh2_950_c70/model_jit.pt
$PY tools/air_stops.py r3d1_725 r3d1_775 r3d1_825 tqh2_950 2>&1 | grep -v dash10
