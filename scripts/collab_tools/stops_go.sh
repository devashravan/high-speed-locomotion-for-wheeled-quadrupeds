#!/usr/bin/env bash
# Joint-stop margin check (26 Nov). Smoke: one run, print the jpos shape; then the full sweep -> speed/stops.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
if [ "$1" = "smoke" ]; then
  cd rith
  PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 timeout 600 $PY scripts/eval_scenario_dhav1w.py --policy $C/pkg_ys3_620_c60/model_620_jit.pt \
    --name st --leg-curve measured --no-plot --seed 0 --noise-seed 0 --obs-noise 1 --cmd-vel 0 0 max --duration 3 \
    --derate-margin 0.05 --out /tmp/claude_stops_smoke > /tmp/claude_stops_smoke.log 2>&1
  echo exit $?; tail -3 /tmp/claude_stops_smoke.log
  $PY -c "import numpy as n; z=n.load('/tmp/claude_stops_smoke/timeseries.npz'); print(sorted(z.keys())); print(z['jpos'].shape, z['cmd_wz'].max())"
  rm -rf /tmp/claude_stops_smoke /tmp/claude_stops_smoke.log
  exit 0
fi
$PY tools/stop_eval.py speed/stops \
  ys3_620=$C/pkg_ys3_620_c60/model_620_jit.pt clone718=$C/pkg_r3d0b_718_c70/model_jit.pt \
  tqwa750=$C/pkg_tqwa_750_c70/model_jit.pt rtpd960=$C/pkg_rtpd_960_c70/model_jit.pt \
  tqh1_925=$C/pkg_tqh1_925_c70/model_jit.pt tqf769=$C/pkg_tqf_769_c70/model_jit.pt \
  robust3=$C/pkg_robust3/model_1000_jit.pt > speed/stops.txt 2>&1
