#!/usr/bin/env bash
# Training machine (4 Dec, drift fix step 3 gates): after m23 and m23c, (0) keep only each run's final checkpoint (disk
# floor), (1) replay study (scripted 3 -> 20 ms jumps vs sham) for m23 and m23c, (2) timing sweep factors on seeds 0-11,
# (3) 36 paired dashes at 0 / 20 ms and blocks vs m22.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python
until grep -a -q TRAIN_EXIT $H/m16p/m23c.log 2>/dev/null; do
  if grep -a -q TRAIN_EXIT $H/m16p/m23.log 2>/dev/null && [ ! -f $H/obj4/m23_trimmed ]; then
    L=$(ls -d $R/*_m23 | tail -1); K=$(ls $L | grep -o "model_[0-9]*\.pt" | sort -t_ -k2 -n | tail -1)
    for f in $(ls $L | grep -o "model_[0-9]*\.pt" | sort -u); do [ "$f" != "$K" ] && rm -f $L/$f $L/${f%.pt}_jit.pt; done
    touch $H/obj4/m23_trimmed
  fi
  sleep 30
done
echo "start $(date +%H:%M)" > $H/obj4/m23_eval.log
for lab in m23 m23c; do
  L=$(ls -d $R/*_$lab | tail -1); K=$(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n | tail -1)
  for f in $(ls $L | grep -o "model_[0-9]*\.pt" | sort -u); do [ "$f" != "${K%_jit.pt}.pt" ] && rm -f $L/$f $L/${f%.pt}_jit.pt; done
  mkdir -p $H/ckpt/pkg_$lab; cp $L/$K $H/ckpt/pkg_$lab/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_$lab/
  echo "$lab checkpoint $K" >> $H/obj4/m23_eval.log
done
gzip -9 $H/m16p/m23.log $H/m16p/m23c.log 2>/dev/null
df -Pm / | tail -1 >> $H/obj4/m23_eval.log
cd $H/obj4
R_PY=$PY R_EV=$H/rith_slope R_XML=$H/rith_slope/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml R_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1 \
  $PY -W ignore replay.py run m23=$H/ckpt/pkg_m23 m23c=$H/ckpt/pkg_m23c >> m23_eval.log 2>&1
echo REPLAY_DONE >> m23_eval.log
for lab in m23 m23c; do
  S4_FACTORS=nominal,jit0-20,cjit100,cjit500,fix20 S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=18 S4_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1 \
    $PY -W ignore sweep4.py run $lab=$H/ckpt/pkg_$lab 0-11 >> m23_eval.log 2>&1
done
echo SWEEP_DONE >> m23_eval.log
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> $H/obj4/m23_eval.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("m22", C + "/pkg_m22"), ("m23", C + "/pkg_m23"), ("m23c", C + "/pkg_m23c")]
jobs = [(l, p, c, s) for l, p in pk for c in ("dash0", "dash20", "blocks10") for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("m23_extra.json", "w"))
for cand in ("m23", "m23c"):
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
echo M23_EVAL_EXIT >> $H/obj4/m23_eval.log
df -Pm / | tail -1 >> $H/obj4/m23_eval.log
