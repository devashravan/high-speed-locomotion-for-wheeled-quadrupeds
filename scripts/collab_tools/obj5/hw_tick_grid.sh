#!/usr/bin/env bash
# Laptop (5 Dec, Mars unreachable): missed-tick grid, m36b, W 34, delay 6 ms, commands 6 / 7, p 0 / 0.02 / 0.05 / 0.1,
# seeds 1-3, two at a time; then a summary table.
source "/d/inter iit/collab/obj5/hw_tick.sh"
J=()
for C in 7 6; do for P in 0.0 0.02 0.05 0.1; do for S in 1 2 3; do J+=("$C $P $S"); done; done; done
i=0
while [ $i -lt ${#J[@]} ]; do
  set -- ${J[$i]}; [ -f "D:/inter iit/collab/obj5/rt_runs/hwtick/c$1_l6_p$2_s$3/metrics.json" ] || run_one $1 6 $2 $3 &
  i=$((i + 1))
  if [ $i -lt ${#J[@]} ]; then set -- ${J[$i]}; [ -f "D:/inter iit/collab/obj5/rt_runs/hwtick/c$1_l6_p$2_s$3/metrics.json" ] || run_one $1 6 $2 $3 & fi
  i=$((i + 1)); wait
done
"D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" - <<'EOF'
import json, glob, os, collections
R = collections.defaultdict(list)
for f in glob.glob(r"D:\inter iit\collab\obj5\rt_runs\hwtick\c*_l6_p*_s*\metrics.json"):
    k = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]
    m = json.load(open(f))["metrics"]
    R[k].append((m["end_reason"], m["vx_peak"], m.get("dash_time_s") or float("nan"), m["wheel_gap_min_mm"]))
for k in sorted(R):
    v = R[k]
    print(f"{k:16s} n {len(v)} fails {sum(e != 'distance' for e, *_ in v)} peak {sum(x[1] for x in v) / len(v):.2f} "
          f"t100 {sum(x[2] for x in v) / len(v):.2f} gap min {min(x[3] for x in v):.0f}")
EOF
echo HWTICK_DONE
