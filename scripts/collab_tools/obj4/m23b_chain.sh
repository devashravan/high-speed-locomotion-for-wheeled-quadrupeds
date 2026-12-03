#!/usr/bin/env bash
# Training machine (4 Dec): wait for m23, train m23b, then evaluate m23 and m23b vs m22: replay (scripted jumps vs sham),
# timing sweep seeds 0-11, 36 paired dashes 0 / 20 ms + blocks. Keeps only each run's final checkpoint (disk floor).
set -u
H=$HOME/claude_stab; M=$H/m16p; R=$M/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python
trim() {  # keep only the newest checkpoint of run $1
  L=$(ls -d $R/*_$1 | tail -1); K=$(ls $L | grep -o "model_[0-9]*\.pt" | sort -t_ -k2 -n | tail -1)
  for f in $(ls $L | grep -o "model_[0-9]*\.pt" | sort -u); do [ "$f" != "$K" ] && rm -f $L/$f $L/${f%.pt}_jit.pt; done
  mkdir -p $H/ckpt/pkg_$1; cp $L/${K%.pt}_jit.pt $H/ckpt/pkg_$1/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_$1/
  echo "$1 checkpoint ${K%.pt}_jit.pt" >> $H/obj4/m23b_eval.log
}
: > $H/obj4/m23b_eval.log
until grep -a -q TRAIN_EXIT $M/m23.log 2>/dev/null; do sleep 30; done
sleep 5
trim m23
cd $M && PYTHON=$PY bash train/run_stage.sh m23b > m23b.log 2>&1; echo "TRAIN_EXIT $?" >> m23b.log
trim m23b
gzip -9 $M/m23.log $M/m23b.log $M/m23c.log 2>/dev/null
df -Pm / | tail -1 >> $H/obj4/m23b_eval.log
cd $H/obj4
R_PY=$PY R_EV=$H/rith_slope R_XML=$H/rith_slope/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml R_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1 \
  $PY -W ignore replay.py run m23=$H/ckpt/pkg_m23 m23b=$H/ckpt/pkg_m23b >> m23b_eval.log 2>&1
echo REPLAY_DONE >> m23b_eval.log
for lab in m23 m23b; do
  S4_FACTORS=nominal,jit0-20,cjit100,cjit500,fix20 S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=18 S4_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1 \
    $PY -W ignore sweep4.py run $lab=$H/ckpt/pkg_$lab 0-11 >> m23b_eval.log 2>&1
done
echo SWEEP_DONE >> m23b_eval.log
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> $H/obj4/m23b_eval.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("m22", C + "/pkg_m22"), ("m23", C + "/pkg_m23"), ("m23b", C + "/pkg_m23b")]
jobs = [(l, p, c, s) for l, p in pk for c in ("dash0", "dash20", "blocks10") for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("m23b_extra.json", "w"))
for cand in ("m23", "m23b"):
    for c in ("dash0", "dash20", "blocks10"):
        a = {r["seed"]: r for r in out[cand] if r["cell"] == c}
        b = {r["seed"]: r for r in out["m22"] if r["cell"] == c}
        ok = lambda d: sum(r.get("ok", False) for r in d.values())
        line = f"EXTRA {cand:5s} {c:8s} ok {ok(a)}/36 m22 {ok(b)}/36"
        if c != "blocks10":
            dp = np.array([a[s]["peak"] - b[s]["peak"] for s in a])
            dt = np.array([a[s]["time"] - b[s]["time"] for s in a])
            line += f" | paired peak {dp.mean():+.4f} (t {dp.mean() / (dp.std(ddof=1) / 6):+.1f}) time {dt.mean():+.4f} (t {dt.mean() / (dt.std(ddof=1) / 6):+.1f})"
        print(line)
EOF
echo M23B_EVAL_EXIT >> $H/obj4/m23b_eval.log
df -Pm / | tail -1 >> $H/obj4/m23b_eval.log
