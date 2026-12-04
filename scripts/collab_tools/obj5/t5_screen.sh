#!/usr/bin/env bash
# Laptop (4 Dec): T5 teacher screen (t4teach.py mode 2, speed-consistent view). Reason (t4_screen.log): T4a showed the
# "flat out" level at mid commands, so m22 believed it was faster and under-tracked cmd 4 (3.58 at W 33, 3.24 at W 28);
# g1 (no lie at mid commands, rim-proxy gate) tracks cmd 3-4 at W 33 but under-tracks cmd 5 at W 28 (3.95).
# T5 shows m22 the wheel speed it would see on its own 40 rad/s wheel at the estimated body speed. Same cells as T4.
# Waits for the near-limit governor screen (2 evaluators max on the laptop).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
P="D:/inter iit/collab/obj5/pk"
until grep -q NLGOV_DONE nlgov_screen.log 2>/dev/null; do sleep 20; done
for W in 34 33 30 28 26; do
  mkdir -p pk/t5_w$W; cp pk/id/deploy.yaml pk/t5_w$W/
  "$PY" -W ignore t4teach.py pk/id/final.pt pk/t5_w$W/final.pt 2 $W 0.2 0 > /dev/null
done
export Z5_JOBS=2
for W in 34 30 26; do Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "t5_w$W=$P/t5_w$W" 0-1 $W; done
for W in 33 28; do Z5_CELLS=cmd2,cmd3,cmd4,cmd5 "$PY" -W ignore zero5.py run "t5_w$W=$P/t5_w$W" 0-0 $W; done
"$PY" z5_partial.py t5_w34 t5_w30 t5_w26 t5_w33 t5_w28
echo T5_DONE
