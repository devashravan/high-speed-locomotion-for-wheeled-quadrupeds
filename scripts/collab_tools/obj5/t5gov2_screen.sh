#!/usr/bin/env bash
# Laptop (4 Dec): T5 + near-top governor 0.90 above 29 rad/s self-contacted on 4 / 4 dashes (rear calf vs hip, ~90 steps,
# W 34 and 30; t5gov_screen.log). Gentler governors on T5, W 34, seeds 0-1, physics-step logs (self-contact pairs,
# motor rules, 100 m): g94t29 / g90t31 / g94t31.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
for v in "t5g94t29 0.94 29" "t5g90t31 0.90 31" "t5g94t31 0.94 31"; do
  set -- $v; mkdir -p pk/$1; cp pk/id/deploy.yaml pk/$1/
  "$PY" -W ignore wcap.py pk/t5_w34/final.pt pk/$1/final.pt $2 0 $3 > /dev/null
done
source rt_run.sh
run subon t5_w34 34 0 1 & run subon t5g94t29 34 0 0; wait
run subon t5g94t29 34 0 1 & run subon t5g90t31 34 0 0; wait
run subon t5g90t31 34 0 1 & run subon t5g94t31 34 0 0; wait
run subon t5g94t31 34 0 1
"$PY" rt_rules.py t5_w34 t5g_w34 t5g94t29 t5g90t31 t5g94t31 -- 34 0
"$PY" - << 'EOF'
import json, os
B = r"D:\inter iit\collab\obj5\rt_runs"
for a in ("t5_w34", "t5g_w34", "t5g94t29", "t5g90t31", "t5g94t31"):
    for s in (0, 1):
        p = os.path.join(B, a, f"subon_w34_l0_s{s}", "metrics.json")
        if os.path.exists(p):
            d = json.load(open(p))
            m = d["metrics"]
            print(f"  {a:9s} s{s}: 100 m {m['dash_time_s']:.2f} peak {m['vx_peak']:.3f} pitch_pk {m['pitch_peak_deg']:+.1f} self-contacts {d['contacts'].get('self_pairs')}")
EOF
echo T5GOV2_DONE
