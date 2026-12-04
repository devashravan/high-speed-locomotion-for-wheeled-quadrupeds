#!/usr/bin/env bash
# Laptop (4 Dec; team lead: "not really a huge fan of these hard thresholds"). T6 = T5 + continuous speed feedback on
# the command m22 is shown, c' = clamp(c + k (c - calib(v_hat)), 0, 7): one teacher for every speed, no 5.5 m/s split.
# k = 1 and 2. Tracking cmd 2-6 at W 33 / 28 (seeds 0-1); dash W 34 / 30 / 26 (seeds 0-1).
# References on cmd 6 (new cell): T5 and m26 @6000. Note: the cmd cells average vx over t = 4-8 s, so cmd 6 includes
# part of the acceleration for every arm (comparison only).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
P="D:/inter iit/collab/obj5/pk"
for W in 34 33 30 28 26; do
  for k in 1 2; do
    mkdir -p pk/t6k${k}_w$W; cp pk/id/deploy.yaml pk/t6k${k}_w$W/
    "$PY" -W ignore t4teach.py pk/id/final.pt pk/t6k${k}_w$W/final.pt 2 $W 0.2 0 $k > /dev/null
  done
done
export Z5_JOBS=2
for W in 33 28; do
  Z5_CELLS=cmd2,cmd3,cmd4,cmd5,cmd6 "$PY" -W ignore zero5.py run "t6k1_w$W=$P/t6k1_w$W" "t6k2_w$W=$P/t6k2_w$W" 0-1 $W
  Z5_CELLS=cmd6 "$PY" -W ignore zero5.py run "t5c6_w$W=$P/t5_w$W" "m26c6_w$W=$P/m26_6000" 0-1 $W
done
for W in 34 30 26; do
  Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "t6k1_w$W=$P/t6k1_w$W" "t6k2_w$W=$P/t6k2_w$W" 0-1 $W
done
"$PY" z5_partial.py t6k1_w33 t6k2_w33 t5c6_w33 m26c6_w33 t6k1_w28 t6k2_w28 t5c6_w28 m26c6_w28 t6k1_w34 t6k2_w34 t6k1_w30 t6k2_w30 t6k1_w26 t6k2_w26
echo T6_DONE
