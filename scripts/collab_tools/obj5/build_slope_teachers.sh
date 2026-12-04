#!/usr/bin/env bash
# Laptop: slope-teacher candidates = rt3x stack with VBias (3 Dec slope rule, finalist A gates) under X6's base:
#   x5500 -> VBias(b, s 0.10:0.24, c 3:4, ih 1) -> X6 feedback k3 -> wheel cap 0.90/27 -> rear trim 0.12 -> rear thighs +0.03
#   -> front trim 0.08.  rt3s35 = b 3.5, rt3s25 = b 2.5.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { n=$1; b=$2
  mkdir -p pk/t_${n}_1 pk/t_${n}_2 pk/t_${n}_3 pk/t_${n}_4 pk/t_${n}_5 pk/t_${n}_6 pk/$n
  cp pk/x6k3/deploy.yaml pk/$n/
  "$PY" -W ignore slope_tools/vbias.py pk/x5500/final.pt pk/t_${n}_1/final.pt "b=$b,s=0.10:0.24,c=3.0:4.0,ih=1" | tail -2
  "$PY" -W ignore x6teach.py pk/t_${n}_1/final.pt pk/id/final.pt pk/t_${n}_2/final.pt 3 | tail -1
  "$PY" -W ignore kcap.py pk/t_${n}_2/final.pt pk/t_${n}_3/final.pt 0.90 0 rear 0.90 27 99 | tail -1
  "$PY" -W ignore kret.py pk/t_${n}_3/final.pt pk/t_${n}_4/final.pt 0.12 | tail -1
  "$PY" -W ignore joff.py pk/t_${n}_4/final.pt pk/t_${n}_5/final.pt "9:0.03,13:0.03" | tail -1
  "$PY" -W ignore kfront.py pk/t_${n}_5/final.pt pk/$n/final.pt 0.08 | tail -1
}
mk rt3s35 3.5
mk rt3s25 2.5
ls -la pk/rt3s35 pk/rt3s25
