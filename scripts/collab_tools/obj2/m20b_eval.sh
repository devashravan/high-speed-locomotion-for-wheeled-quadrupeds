#!/usr/bin/env bash
# Training machine (autopilot): evaluate m20b @5033 against m18v (m18v's panel / blocks runs are cached from the m20
# evaluation). Waits for the objective-3 confirm run to finish (evaluator process limit). Panel seeds 3-14, blocks
# seeds 15-50, then the battery on noise seeds 0-2.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
until grep -q C3B_EXIT $H/obj3/confirm3b.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m20b | tail -1)
mkdir -p $H/ckpt/pkg_m20b_5033 $H/ckpt/pkg_q_m20b
cp $L/model_5033_jit.pt $H/ckpt/pkg_m20b_5033/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_m20b_5033/
cp $L/model_5033_jit.pt $H/ckpt/pkg_q_m20b/model_jit.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_q_m20b/
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh eval_ckpt.py run 3-14 pkg_m18v_4724=$H/ckpt/pkg_m18v_4724 m20b_5033=$H/ckpt/pkg_m20b_5033 > evalck_m20b.log 2>&1
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - >> evalck_m20b.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import eval_ckpt, spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("pkg_m18v_4724", C + "/pkg_m18v_4724"), ("m20b_5033", C + "/pkg_m20b_5033")]
jobs = [(l, p, "blocks10", s) for l, p in pk for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("blocks_m20b.json", "w"))
for l, rr in out.items():
    print("BLOCKS", l, sum(r.get("ok", False) for r in rr), "/", len(rr))
EOF
echo PANEL_DONE >> evalck_m20b.log
bash qualify_ckpt.sh m20b m20b=pkg_q_m20b
for n in 0 1 2; do cp summary_qb_m18v_n$n.csv summary_qk_m20b_m18v_n$n.csv; done
$HOME/venvs/dhav/bin/python qual_count.py . m20b m18v m20b >> qual_m20b.txt
echo M20B_EVAL_EXIT >> evalck_m20b.log
