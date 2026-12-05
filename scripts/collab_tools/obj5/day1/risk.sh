#!/usr/bin/env bash
# 5 Dec risk checks on m36b / ff04 / m38 (and m39 when packaged): joint friction / armature, IMU tilt under
# acceleration, policy loop rate 45.5 / 55.6 Hz (control 50 Hz at 1 ms physics). cmd 7, W34, seeds 0-11, 4 tasks.
# Plus a buzz check (actions kept): nominal dash + steady cmd 3, seeds 0-2, lag-1 autocorrelation of action steps.
H=$HOME/claude_stab; cd $H/obj5
PY=$HOME/venvs/dhav/bin/python
mk() { p=$H/ckpt/pkg_$1; [ -f $p/deploy.yaml ] || return 1
  for hz in 45:0.022 50:0.02 55:0.018; do n=${hz%%:*}; dt=${hz##*:}; dec=$(python3 -c "print(round($dt/0.001))")
    sed -e "s#^policy_dt:.*#policy_dt: $dt#" -e "s#^decimation:.*#decimation: $dec#" -e "s#^sim_dt:.*#sim_dt: 0.001#" $p/deploy.yaml > $p/deploy_hz$n.yaml
  done; }
F=jfric02,jfric05,imuacc_p,imuacc_m,hz50s,hz45,hz55
for p in "$@"; do
  mk $p || { echo "no pkg $p"; continue; }
  HW_PKG=pkg_$p nice -n 5 $PY -W ignore hw2_sweep_new.py rk_$p 7.0 12 10 $F dash,push,brake,un4 34 > hw2/rk_$p.out 2>&1
done
echo RISK_EXIT > day1/risk_$1.done
