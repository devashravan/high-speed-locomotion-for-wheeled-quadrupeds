#!/usr/bin/env bash
# Training machine (autopilot): evaluate m21 (m20b recipe + rear-forward standing stance in the teacher) against m20b.
# (1) objective-3 standing cells (energy retained?) seeds 3-14; (2) objective-2 panel + blocks / uneven 8 seeds 3-14 and
# flat dashes 0 / 20 ms seeds 15-50 (the launch-cost question, Codex 231); (3) battery noise seeds 0-2.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python
until grep -a -q TRAIN_EXIT $H/m16p/m21.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m21 | tail -1); K=$(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n | tail -1)
mkdir -p $H/ckpt/pkg_m21 $H/ckpt/pkg_q_m21
cp $L/$K $H/ckpt/pkg_m21/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_m21/
cp $L/$K $H/ckpt/pkg_q_m21/model_jit.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_q_m21/
echo "m21 checkpoint $K" > $H/obj3/m21_eval.log
cd $H/obj3
S3_PY=$PY S3_EV=$H/rith_slope S3_XML=$H/rith_slope/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml S3_JOBS=16 S3_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1 \
  $PY -W ignore - >> m21_eval.log 2>&1 <<'EOF'
import json, os
import numpy as np
import spanel3 as P
C = "/home/mars/claude_stab/ckpt"
cells = ("stand", "stand_pf", "stand_pr", "stand_up15", "stand_dn15", "gostop", "brake")
out = {}
for lab, pkg in (("m20b", C + "/pkg_m20b_5033"), ("m21", C + "/pkg_m21")):
    P.PARENT = pkg; P.PTAG = lab
    out[lab] = P.evaluate_many([(lab, None)], range(3, 15), cells=cells)[lab]
json.dump(out, open("m21_stand.json", "w"))
v = lambda rr, c, k: np.array([next(r[k] for r in rr if r["cell"] == c and r["seed"] == s) for s in range(3, 15)], dtype=float)
for c in cells:
    for m in ("E300", "cu", "mech_W", "pitch_max"):
        a, b = v(out["m21"], c, m), v(out["m20b"], c, m)
        d = (100 * (a / b - 1)) if m != "pitch_max" else (a - b)
        print(f"STAND {c:11s} {m:9s} m21 vs m20b {d.mean():+7.2f}{' %' if m != 'pitch_max' else ' deg'} +- {d.std(ddof=1):.2f}")
print("FAILS m21", [(r["cell"], r["seed"]) for r in out["m21"] if not r["ok"]], "m20b", [(r["cell"], r["seed"]) for r in out["m20b"] if not r["ok"]])
EOF
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh eval_ckpt.py run 3-14 m20b_5033=$H/ckpt/pkg_m20b_5033 m21=$H/ckpt/pkg_m21 >> $H/obj3/m21_eval.log 2>&1
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> $H/obj3/m21_eval.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("m20b_5033", C + "/pkg_m20b_5033"), ("m21", C + "/pkg_m21")]
jobs = [(l, p, c, s) for l, p in pk for c in ("dash0", "dash20", "blocks10") for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("m21_extra.json", "w"))
for c in ("dash0", "dash20", "blocks10"):
    a = {r["seed"]: r for r in out["m21"] if r["cell"] == c}; b = {r["seed"]: r for r in out["m20b_5033"] if r["cell"] == c}
    ok = lambda d: sum(r.get("ok", False) for r in d.values())
    line = f"EXTRA {c:8s} ok m21 {ok(a)}/36 m20b {ok(b)}/36"
    if c != "blocks10":
        dp = np.array([a[s]["peak"] - b[s]["peak"] for s in a]); dt = np.array([a[s]["time"] - b[s]["time"] for s in a])
        line += f" | paired peak {dp.mean():+.4f} +- {dp.std(ddof=1):.4f} (t {dp.mean() / (dp.std(ddof=1) / 6):+.1f}) time {dt.mean():+.4f} +- {dt.std(ddof=1):.4f} (t {dt.mean() / (dt.std(ddof=1) / 6):+.1f})"
    print(line)
EOF
echo PANEL_DONE >> $H/obj3/m21_eval.log
bash qualify_ckpt.sh m21 m21=pkg_q_m21
for n in 0 1 2; do cp summary_qk_m20b_m20b_n$n.csv summary_qk_m21_m20b_n$n.csv; done
$PY qual_count.py . m21 m20b m21 >> $H/obj3/m21_eval.log
echo M21_EVAL_EXIT >> $H/obj3/m21_eval.log
