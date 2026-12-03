#!/usr/bin/env bash
# Training machine (autopilot, Codex 232): after m22's battery, (1) uneven 8 cm at fixed 20 ms on seeds 12-47 for m20b
# and m22 (the sweep showed 2 m22 failures on seeds 9 / 10 that m20b passes); (2) full traces of m22 under drifting
# delay (tau 100 ms) on dash seed 0, push seed 0, brake seed 1, kept for the mechanism analysis.
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj4
until grep -q M22_EVAL_EXIT m22_eval.log 2>/dev/null; do sleep 30; done
S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=18 S4_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1 $PY -W ignore - > m22_check.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import sweep4 as S
C = "/home/mars/claude_stab/ckpt"
pk = [("m20b", C + "/pkg_m20b_5033"), ("m22", C + "/pkg_m22")]
jobs = [(l, p, "fix20", "uneven8", s) for l, p in pk for s in range(12, 48)]
with ThreadPoolExecutor(18) as ex:
    runs = list(ex.map(S._run, jobs))
for l, p in pk:
    rr = [r for j, r in zip(jobs, runs) if j[0] == l]
    print("UNEVEN8_FIX20", l, sum(r["ok"] for r in rr), "/", len(rr), [(r["seed"], "fell" if r["fell"] else "self" if r["selfc"] else "nd") for r in rr if not r["ok"]])
EOF
S4_TS=1 S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=6 S4_KEEP=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY -W ignore - >> m22_check.log 2>&1 <<'EOF'
from concurrent.futures import ThreadPoolExecutor
import sweep4 as S
C = "/home/mars/claude_stab/ckpt"
jobs = [("m22ts", C + "/pkg_m22", "cjit100", c, s) for c, s in (("dash", 0), ("push", 0), ("brake", 1))]
jobs += [("m20bts", C + "/pkg_m20b_5033", "cjit100", c, s) for c, s in (("dash", 0), ("push", 0), ("brake", 1))]
with ThreadPoolExecutor(6) as ex:
    for r in ex.map(S._run, jobs):
        print("TRACE", r)
EOF
echo CHECK_DONE >> m22_check.log
