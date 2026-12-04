#!/usr/bin/env bash
# Laptop: faster-on-rough teacher candidates = rt3q10 stack with the base's shake view capped at Qref(v) (qs 1.0), so the
# proportional drop alone slows it: rt3d10 / rt3d15 / rt3d20 = kq 1.0 / 1.5 / 2.0. Parity: rt3q10 rebuilt with qs 0.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { n=$1; kq=$2; qs=$3
  mkdir -p pk/t_${n}_2 pk/t_${n}_3 pk/t_${n}_4 pk/t_${n}_5 pk/$n
  cp pk/x6k3/deploy.yaml pk/$n/
  "$PY" -W ignore x6qteach.py pk/t_rt3s35_1/final.pt pk/id/final.pt pk/t_${n}_2/final.pt 3 $kq 3.0 2.0 $qs | tail -3
  "$PY" -W ignore kcap.py pk/t_${n}_2/final.pt pk/t_${n}_3/final.pt 0.90 0 rear 0.90 27 99 | tail -1
  "$PY" -W ignore kret.py pk/t_${n}_3/final.pt pk/t_${n}_4/final.pt 0.12 | tail -1
  "$PY" -W ignore joff.py pk/t_${n}_4/final.pt pk/t_${n}_5/final.pt "9:0.03,13:0.03" | tail -1
  "$PY" -W ignore kfront.py pk/t_${n}_5/final.pt pk/$n/final.pt 0.08 | tail -1
}
mk rt3q10p 1.0 0.0
mk rt3d10 1.0 1.0
mk rt3d15 1.5 1.0
mk rt3d20 2.0 1.0
echo "rt3q10 vs rebuilt (qs 0):"; "$PY" -W ignore cmp_jits.py pk/rt3q10/final.pt pk/rt3q10p/final.pt
for n in rt3d10 rt3d15 rt3d20; do echo "rt3q10 vs $n:"; "$PY" -W ignore cmp_jits.py pk/rt3q10/final.pt pk/$n/final.pt; done
