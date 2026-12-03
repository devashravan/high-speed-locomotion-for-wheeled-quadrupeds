#!/usr/bin/env bash
# Training machine (autopilot): evaluate m22b against m22. (1) timing factors of the sweep on seeds 0-11 (paired with
# m22's cached sweep); (2) flat dashes 0 / 20 ms and blocks on seeds 15-50 (paired with m22's cached runs).
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python
until grep -a -q TRAIN_EXIT $H/m16p/m22b.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m22b | tail -1); K=$(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n | tail -1)
mkdir -p $H/ckpt/pkg_m22b
cp $L/$K $H/ckpt/pkg_m22b/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_m22b/
echo "m22b checkpoint $K" > $H/obj4/m22b_eval.log
cd $H/obj4
S4_FACTORS=nominal,jit0-20,cjit100,cjit500,fix20 S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=18 S4_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1 \
  $PY -W ignore sweep4.py run m22b=$H/ckpt/pkg_m22b 0-11 >> m22b_eval.log 2>&1
echo SWEEP_DONE >> m22b_eval.log
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> $H/obj4/m22b_eval.log 2>&1 <<'EOF'
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("m22", C + "/pkg_m22"), ("m22b", C + "/pkg_m22b")]
jobs = [(l, p, c, s) for l, p in pk for c in ("dash0", "dash20", "blocks10") for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
for c in ("dash0", "dash20", "blocks10"):
    a = {r["seed"]: r for r in out["m22b"] if r["cell"] == c}
    b = {r["seed"]: r for r in out["m22"] if r["cell"] == c}
    ok = lambda d: sum(r.get("ok", False) for r in d.values())
    line = f"EXTRA {c:8s} ok m22b {ok(a)}/36 m22 {ok(b)}/36"
    if c != "blocks10":
        dp = np.array([a[s]["peak"] - b[s]["peak"] for s in a])
        dt = np.array([a[s]["time"] - b[s]["time"] for s in a])
        line += f" | paired peak {dp.mean():+.4f} (t {dp.mean() / (dp.std(ddof=1) / 6):+.1f}) time {dt.mean():+.4f} (t {dt.mean() / (dt.std(ddof=1) / 6):+.1f})"
    print(line)
EOF
echo M22B_EVAL_EXIT >> $H/obj4/m22b_eval.log
