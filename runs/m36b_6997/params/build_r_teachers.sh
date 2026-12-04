#!/usr/bin/env bash
# Laptop: rough-stride teacher candidates = rt3q10 with the base wrapped in RBias (slope rule as rt3s35 + rough-ground
# speed-estimate bias rb, gated by shake above Qref(v) and command 3-4): rt3r075 / rt3r15 / rt3r25 = rb 0.75 / 1.5 / 2.5.
# Then X6Q (k 3, kq 1.0) -> wheel cap 0.90/27 -> rear trim 0.12 -> rear thighs +0.03 -> front trim 0.08 (as rt3q10).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { n=$1; rb=$2
  mkdir -p pk/t_${n}_1 pk/t_${n}_2 pk/t_${n}_3 pk/t_${n}_4 pk/t_${n}_5 pk/$n
  cp pk/x6k3/deploy.yaml pk/$n/
  "$PY" -W ignore rbias.py pk/x5500/final.pt pk/t_${n}_1/final.pt "b=3.5,s=0.10:0.24,c=3.0:4.0,rb=$rb,qw=1.0" | tail -3
  "$PY" -W ignore x6qteach.py pk/t_${n}_1/final.pt pk/id/final.pt pk/t_${n}_2/final.pt 3 1.0 3.0 2.0 | tail -1
  "$PY" -W ignore kcap.py pk/t_${n}_2/final.pt pk/t_${n}_3/final.pt 0.90 0 rear 0.90 27 99 | tail -1
  "$PY" -W ignore kret.py pk/t_${n}_3/final.pt pk/t_${n}_4/final.pt 0.12 | tail -1
  "$PY" -W ignore joff.py pk/t_${n}_4/final.pt pk/t_${n}_5/final.pt "9:0.03,13:0.03" | tail -1
  "$PY" -W ignore kfront.py pk/t_${n}_5/final.pt pk/$n/final.pt 0.08 | tail -1
}
mk rt3r00 0.0
mk rt3r075 0.75
mk rt3r15 1.5
mk rt3r25 2.5
echo "rt3q10 vs rt3r00 (rb 0, must be ~0):"; "$PY" -W ignore cmp_jits.py pk/rt3q10/final.pt pk/rt3r00/final.pt
for n in rt3r075 rt3r15 rt3r25; do echo "rt3q10 vs $n:"; "$PY" -W ignore cmp_jits.py pk/rt3q10/final.pt pk/$n/final.pt; done
