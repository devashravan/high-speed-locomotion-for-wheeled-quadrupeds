#!/usr/bin/env bash
# Training machine (autopilot): evaluate m22 against m20b after training. (1) timing factors of the sweep on the same
# seeds 0-11 as m20b's sweep (paired); (2) panel seeds 3-14 + flat dashes 0 / 20 ms seeds 15-50 (paired with m20b's
# cached runs); (3) battery noise seeds 0-2.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python
until grep -a -q TRAIN_EXIT $H/m16p/m22.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m22 | tail -1); K=$(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n | tail -1)
mkdir -p $H/ckpt/pkg_m22 $H/ckpt/pkg_q_m22
cp $L/$K $H/ckpt/pkg_m22/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_m22/
cp $L/$K $H/ckpt/pkg_q_m22/model_jit.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_q_m22/
echo "m22 checkpoint $K" > $H/obj4/m22_eval.log
cd $H/obj4
S4_FACTORS=nominal,jit0-20,cjit100,cjit500,fix20,obslag20,obsjit S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=18 S4_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1 \
  $PY -W ignore sweep4.py run m22=$H/ckpt/pkg_m22 0-11 >> m22_eval.log 2>&1
echo SWEEP_DONE >> m22_eval.log
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh eval_ckpt.py run 3-14 m20b_5033=$H/ckpt/pkg_m20b_5033 m22=$H/ckpt/pkg_m22 >> $H/obj4/m22_eval.log 2>&1
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> $H/obj4/m22_eval.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("m20b_5033", C + "/pkg_m20b_5033"), ("m22", C + "/pkg_m22")]
jobs = [(l, p, c, s) for l, p in pk for c in ("dash0", "dash20", "blocks10") for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("m22_extra.json", "w"))
for c in ("dash0", "dash20", "blocks10"):
    a = {r["seed"]: r for r in out["m22"] if r["cell"] == c}; b = {r["seed"]: r for r in out["m20b_5033"] if r["cell"] == c}
    ok = lambda d: sum(r.get("ok", False) for r in d.values())
    line = f"EXTRA {c:8s} ok m22 {ok(a)}/36 m20b {ok(b)}/36"
    if c != "blocks10":
        dp = np.array([a[s]["peak"] - b[s]["peak"] for s in a]); dt = np.array([a[s]["time"] - b[s]["time"] for s in a])
        line += f" | paired peak {dp.mean():+.4f} +- {dp.std(ddof=1):.4f} (t {dp.mean() / (dp.std(ddof=1) / 6):+.1f}) time {dt.mean():+.4f} +- {dt.std(ddof=1):.4f} (t {dt.mean() / (dt.std(ddof=1) / 6):+.1f})"
    print(line)
EOF
echo PANEL_DONE >> $H/obj4/m22_eval.log
bash qualify_ckpt.sh m22 m22=pkg_q_m22
for n in 0 1 2; do cp summary_qk_m20b_m20b_n$n.csv summary_qk_m22_m20b_n$n.csv; done
$PY qual_count.py . m22 m20b m22 >> $H/obj4/m22_eval.log
echo M22_EVAL_EXIT >> $H/obj4/m22_eval.log
