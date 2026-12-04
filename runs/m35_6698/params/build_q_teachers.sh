#!/usr/bin/env bash
# Laptop: rt3s35 with the team lead's proportional shake rule inside the teacher (X6Q replaces X6, same k 3):
#   x5500 -> VBias(3.5, s 0.10:0.24, c 3:4, ih 1) -> X6Q(k 3, kq, cmin 3, cf 2) -> wheel cap 0.90/27 -> rear trim 0.12
#   -> rear thighs +0.03 -> front trim 0.08.   rt3q05 = kq 0.5, rt3q10 = kq 1.0, rt3q00 = kq 0 (parity copy of rt3s35)
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { n=$1; kq=$2
  mkdir -p pk/t_${n}_2 pk/t_${n}_3 pk/t_${n}_4 pk/t_${n}_5 pk/$n
  cp pk/x6k3/deploy.yaml pk/$n/
  "$PY" -W ignore x6qteach.py pk/t_rt3s35_1/final.pt pk/id/final.pt pk/t_${n}_2/final.pt 3 $kq 3.0 2.0 | tail -3
  "$PY" -W ignore kcap.py pk/t_${n}_2/final.pt pk/t_${n}_3/final.pt 0.90 0 rear 0.90 27 99 | tail -1
  "$PY" -W ignore kret.py pk/t_${n}_3/final.pt pk/t_${n}_4/final.pt 0.12 | tail -1
  "$PY" -W ignore joff.py pk/t_${n}_4/final.pt pk/t_${n}_5/final.pt "9:0.03,13:0.03" | tail -1
  "$PY" -W ignore kfront.py pk/t_${n}_5/final.pt pk/$n/final.pt 0.08 | tail -1
}
mk rt3q00 0.0
mk rt3q05 0.5
mk rt3q10 1.0
for n in rt3q00 rt3q05 rt3q10; do echo "rt3s35 vs $n:"; "$PY" -W ignore cmp_jits.py pk/rt3s35/final.pt pk/$n/final.pt; done
ls -la pk/rt3q00 pk/rt3q05 pk/rt3q10
