#!/usr/bin/env bash
# Training machine (4 Dec, objective 5 step 1): wheel torque cap screen on the recovered gait (old-wheel-world wrapper
# on m22, k = 40 / 34, c = 0.0609), cap none / 95 % / 85 % of the DC limit at the observed wheel speed, wheel actual max
# W 33 / 34 / 35, 100 m dash at 0 and 20 ms, seeds 0-11. Runs on CPU next to the m24p training (14 jobs).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
P=$H/ckpt/pkg_m22
for v in "e118 0" "c95 0.95" "c85 0.85"; do
  set -- $v; mkdir -p $H/ckpt/pkg_w5_$1; cp $P/deploy.yaml $H/ckpt/pkg_w5_$1/
  $PY -W ignore weq.py $P/final.pt $H/ckpt/pkg_w5_$1/final.pt 1.1765 0.0609 0 0 $2
done
echo "start $(date +%H:%M)" > cap_screen.log
Z5_CELLS=dash0,dash20 Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=14 MUJOCO_GL=egl PYTHONUTF8=1 \
  $PY -W ignore zero5.py run e118=$H/ckpt/pkg_w5_e118 c95=$H/ckpt/pkg_w5_c95 c85=$H/ckpt/pkg_w5_c85 0-11 35,34,33 >> cap_screen.log 2>&1
for l in e118 c95 c85; do $PY zero5.py report $l >> cap_screen.log 2>&1; done
$PY - >> cap_screen.log 2>&1 <<'EOF'
import json, numpy as np
for l in ("e118", "c95", "c85"):
    R = [r for r in json.load(open(f"zero5_{l}.json")) if "err" not in r]
    for W in (35, 34, 33):
        for c in ("dash0", "dash20"):
            a = [r for r in R if r["W"] == W and r["cell"] == c]
            print(f"CAP {l:5s} W {W} {c:6s} n {len(a)} fail {sum(not r['ok'] for r in a)} peak {np.mean([r['peak'] for r in a]):.3f} "
                  f"time {np.nanmean([r['time'] for r in a]):.2f} t20 {np.nanmean([r.get('t20', np.nan) for r in a]):.2f} "
                  f"wheel_sat {np.mean([r['wheel_sat'] for r in a]):.3f} gap {min(r['gap'] for r in a):.0f}")
EOF
echo CAP_EXIT >> cap_screen.log
