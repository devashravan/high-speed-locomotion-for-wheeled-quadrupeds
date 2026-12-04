#!/usr/bin/env bash
# Laptop (4 Dec): T4 teacher screen (t4teach.py; team lead: "yes build T4 and screen it").
#   t4a = g1 structure, deficit from m22's calibrated speed estimate (d0 0.2)
#   t4b = W-proportional view (x 40/W like the friend's teacher) gated by the same deficit (d0 0.2)
#   g1 as the reference on the tracking cells (its W 33-35 dash numbers exist: zero5_g1f.json, rt_runs/g1)
# Cells: dash0 W 34 / 30 / 26 (seeds 0-1); cmd2 / cmd3 / cmd4 / cmd5 at W 33 / 28 (seed 0); physics-step log W 34 s0.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
P="D:/inter iit/collab/obj5/pk"
mk() {  # name W mode d0
  mkdir -p pk/$1_w$2; cp pk/id/deploy.yaml pk/$1_w$2/
  "$PY" -W ignore t4teach.py pk/id/final.pt pk/$1_w$2/final.pt $3 $2 $4 0 > /dev/null
}
for W in 34 33 30 28 26; do mk t4a $W 0 0.2; mk t4b $W 1 0.2; done
mkdir -p pk/g1r && cp pk/g1/final.pt pk/g1/deploy.yaml pk/g1r/
export Z5_JOBS=2
for W in 34 30 26; do
  Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "t4a_w$W=$P/t4a_w$W" "t4b_w$W=$P/t4b_w$W" 0-1 $W
done
for W in 33 28; do
  Z5_CELLS=cmd2,cmd3,cmd4,cmd5 "$PY" -W ignore zero5.py run "t4a_w$W=$P/t4a_w$W" "t4b_w$W=$P/t4b_w$W" "g1r_w$W=$P/g1r" 0-0 $W
done
"$PY" z5_partial.py t4a_w34 t4a_w30 t4a_w26 t4a_w33 t4a_w28 t4b_w34 t4b_w30 t4b_w26 t4b_w33 t4b_w28 g1r_w33 g1r_w28
source rt_run.sh
run subon t4a_w34 34 0 0 & run subon t4b_w34 34 0 0; wait
"$PY" rt_rules.py g1 m26 x5500 t4a_w34 t4b_w34 -- 34 0
"$PY" launch.py 34 0 g1 x5500 t4a_w34 t4b_w34
echo T4_DONE
