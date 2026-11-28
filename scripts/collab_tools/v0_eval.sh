#!/usr/bin/env bash
# Mars: Branch V0 speed evaluation (ChatGPT Round 77). For a run (default a21v0_lr3) and labels 420 / 445 / 494, plus the
# parent and the matched control once: a cap-7.5 package (deploy.yaml lin_vel_x upper bound 7.5, from pkg_a20g_c75; nothing
# else changed), then with the judge-style evaluator (measured leg law, line hold, obs-noise 1, wheel log): 100 m dash at
# "max" (settle 1 s, noise seeds 0-2) and fixed commands 6 / 7 / 7.5 for 10 s (noise seeds 0-1); prop_mech.py on the fixed
# runs; dash summary (time, held, peak). Out: speed/v0/<label>_*, log speed/v0_eval.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/v0; LOG=$H/speed/v0_eval.txt; mkdir -p $O; touch $LOG
RN=${1:-a21v0_lr3}
run() {   # name policy args...
  local n=$1 j=$2; shift 2
  [ -f $O/$n/metrics.json ] && return
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$j" --name $n --out $O/$n --leg-curve measured --no-plot --heading-hold line \
      --seed 0 --obs-noise 1 "$@" > $O/$n.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 6 ] && wait -n
}
evalpol() {   # label jit(cap 7.5 package)
  local L=$1 J=$2
  for ns in 0 1 2; do run ${L}_dash_n$ns $J --noise-seed $ns --cmd-vel max 0 0 --distance 100 --settle-s 1 --duration 40; done
  for v in 6 7 7.5; do for ns in 0 1; do run ${L}_v${v}_n$ns $J --noise-seed $ns --cmd-vel $v 0 0 --settle-s 1 --duration 10; done; done
  wait
  { echo "=== $(date +%H:%M) $L"
    $PY - $O $L <<'EOF'
import json, os, sys
o, l = sys.argv[1], sys.argv[2]
rows = []
for ns in range(3):
    p = os.path.join(o, f"{l}_dash_n{ns}", "metrics.json")
    if os.path.exists(p):
        m = json.load(open(p))["metrics"]
        rows.append((m.get("dash_time_s") or float("nan"), m["vx_held"], m["vx_peak"], m["fell"], m["self_collision"]))
if rows:
    f = lambda i: sum(r[i] for r in rows) / len(rows)
    print(f"dash cap 7.5: 100 m {f(0):.2f} s, held {f(1):.2f}, peak {f(2):.2f}, falls {sum(r[3] for r in rows)}, self {sum(r[4] for r in rows)} (n={len(rows)})")
EOF
    $PY $H/tools/prop_mech.py $(ls -d $O/${L}_v*_n* | grep -v "\.log") 2>&1; } >> $LOG
}
mkpkg() {   # label src_dir N
  local L=$1 R=$2 N=$3 P=$H/ckpt/pkg_${1}_cap75
  mkdir -p $P; cp $R/model_${N}_jit.pt $P/; cp -r $H/ckpt/pkg_a20g_c75/params $P/
  echo $P/model_${N}_jit.pt
}
if ! grep -q "parent_395$" $LOG; then
  evalpol parent_395 $H/ckpt/pkg_a20g_c75/model_395_jit.pt
  R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a21ctl_lr3 | tail -1)
  evalpol ctl_lr3_494 $(mkpkg ctl_lr3_494 $R 494)
fi
for N in 420 445 494; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    sleep 30
  done
  sleep 5
  evalpol ${RN}_$N $(mkpkg ${RN}_$N $R $N)
done
echo V0_EVAL_DONE >> $LOG
