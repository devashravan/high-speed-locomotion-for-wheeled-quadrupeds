#!/usr/bin/env bash
# Training machine (4 Dec, drift fix: detector rule gates). Builds the rule variants here (same torch as the evaluator),
# then (1) scripted 3 -> 20 ms jump replay vs m22's 56/90, (2) false-trigger sweep (nominal, jitter 0-20, drifting tau
# 100 / 500, fixed 20) on 7 cells x seeds 0-11, (3) 36 paired dashes at 0 / 20 ms, blocks 10 cm, uneven 6 cm vs m22.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj4
echo "start $(date +%H:%M)" > dr_eval.log
for v in r85 r95; do mkdir -p $H/ckpt/pkg_d$v; cp $H/ckpt/pkg_m22/deploy.yaml $H/ckpt/pkg_d$v/; done
$PY -W ignore detrule.py $H/ckpt/pkg_m22/final.pt det_model.pt $H/ckpt/pkg_dr85/final.pt 60 -60 0.85 0.10 >> dr_eval.log 2>&1
$PY -W ignore detrule.py $H/ckpt/pkg_m22/final.pt det_model.pt $H/ckpt/pkg_dr95/final.pt 60 -60 0.95 0.04 >> dr_eval.log 2>&1
$PY -W ignore -c "
import torch
b = torch.jit.load('$H/ckpt/pkg_m22/final.pt'); r = torch.jit.load('$H/ckpt/pkg_dr85/final.pt')
x = torch.zeros(4, 360)
print('identity at zero input (gate closed):', float((b(x) - r(x)).abs().max()))
" >> dr_eval.log 2>&1
df -Pm / | tail -1 >> dr_eval.log
export R_PY=$PY R_EV=$H/rith_slope R_XML=$H/rith_slope/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml R_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
$PY -W ignore replay.py run dr85=$H/ckpt/pkg_dr85 dr95=$H/ckpt/pkg_dr95 >> dr_eval.log 2>&1
echo REPLAY_DONE >> dr_eval.log
for lab in dr85 dr95; do
  S4_FACTORS=nominal,jit0-20,cjit100,cjit500,fix20 S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=18 S4_KEEP=0 \
    $PY -W ignore sweep4.py run $lab=$H/ckpt/pkg_$lab 0-11 >> dr_eval.log 2>&1
done
echo SWEEP_DONE >> dr_eval.log
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> $H/obj4/dr_eval.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("m22", C + "/pkg_m22"), ("dr85", C + "/pkg_dr85"), ("dr95", C + "/pkg_dr95")]
cells = ("dash0", "dash20", "blocks10", "uneven")
jobs = [(l, p, c, s) for l, p in pk for c in cells for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("dr_extra.json", "w"))
for cand in ("dr85", "dr95"):
    for c in cells:
        a = {r["seed"]: r for r in out[cand] if r["cell"] == c}
        b = {r["seed"]: r for r in out["m22"] if r["cell"] == c}
        ok = lambda d: sum(r.get("ok", False) for r in d.values())
        line = f"EXTRA {cand:5s} {c:8s} ok {ok(a)}/36 m22 {ok(b)}/36"
        if c.startswith("dash"):
            dp = np.array([a[s]["peak"] - b[s]["peak"] for s in a])
            dt = np.array([a[s]["time"] - b[s]["time"] for s in a])
            line += f" | paired peak {dp.mean():+.4f} (t {dp.mean() / (dp.std(ddof=1) / 6):+.1f}) time {dt.mean():+.4f} (t {dt.mean() / (dt.std(ddof=1) / 6):+.1f})"
        print(line)
EOF
echo DR_EVAL_EXIT >> $H/obj4/dr_eval.log
df -Pm / | tail -1 >> $H/obj4/dr_eval.log
