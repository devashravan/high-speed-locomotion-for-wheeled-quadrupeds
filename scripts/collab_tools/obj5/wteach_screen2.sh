#!/usr/bin/env bash
# Laptop (4 Dec): second teacher screen (Codex 245: earlier ramp edges). T1 ramp 0.80-0.95 lost 0.5 s at W 34, 1.1 s at
# W 30 and 2.5 s at W 26 vs T0 (the stride cue comes too late). Variants: t1a 0.75-0.90, t1b 0.70-0.85, t1c 0.60-0.80.
# Same cells: dash0 W 34 / 30 / 26 (seeds 0-1), cmd2 / cmd3 at W 33 / 28 (seed 0). Waits for the first screen.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
P="D:/inter iit/collab/obj5/pk"
until grep -q WTEACH_DONE wteach_screen.log 2>/dev/null; do sleep 20; done
mk() {  # name W mode r0 r1 k
  mkdir -p pk/$1_w$2; cp pk/id/deploy.yaml pk/$1_w$2/
  "$PY" -W ignore wteach.py pk/id/final.pt pk/$1_w$2/final.pt $2 $3 $4 $5 $6 > /dev/null
}
for W in 34 33 30 28 26; do
  mk t1a $W 1 0.75 0.90 0; mk t1b $W 1 0.70 0.85 0; mk t1c $W 1 0.60 0.80 0
done
export Z5_JOBS=2
for W in 34 30 26; do
  args=(); for t in t1a t1b t1c; do args+=("${t}_w$W=$P/${t}_w$W"); done
  Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "${args[@]}" 0-1 $W
done
for W in 33 28; do
  args=(); for t in t1a t1b t1c; do args+=("${t}_w$W=$P/${t}_w$W"); done
  Z5_CELLS=cmd2,cmd3 "$PY" -W ignore zero5.py run "${args[@]}" 0-0 $W
done
"$PY" z5_partial.py t1a_w34 t1a_w30 t1a_w26 t1a_w33 t1a_w28 t1b_w34 t1b_w30 t1b_w26 t1b_w33 t1b_w28 t1c_w34 t1c_w30 t1c_w26 t1c_w33 t1c_w28
echo WTEACH2_DONE
