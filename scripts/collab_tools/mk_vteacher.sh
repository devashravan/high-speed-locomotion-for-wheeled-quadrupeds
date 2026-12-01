#!/usr/bin/env bash
# Laptop (1 Dec): build the single VECTOR TEACHER around m13 @2980 from the four stateless rules, innermost first:
#   1. deltalat.py  sideways inside the trot: m13's action + what our own p4_track2 @6998 changes in its LEG targets when it
#                   is shown the sideways command (same joint state in both calls: its stance does not enter)
#   2. bturn.py     yaw inside the trot: the base believes it runs straight (yaw command hidden, gyro shifted), wheel-speed
#                   difference, feet to the outside (bank), m13's own small-yaw posture scaled, outward slide cancelled by a
#                   sideways command to rule 1, forward command capped in a hard turn
#   3. gshift.py    below the wheel ceiling: carried frame (m13 steps on the spot, the wheels carry it forward)
#   4. topmap.py    asked 6.0-6.5 is shown as 6.0-7.0 (asked 6.5 = m13 at 7)
# Usage: mk_vteacher.sh <name> [key=value overrides are edited below]   -> rith-eval-local/out/gov/<name>/final.pt (+ stages _1 _2 _3)
set -eu
N=${1:?name}
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
G="D:/inter iit/rith-eval-local/out/gov"
M="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m13_2980"
DONOR="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/p4_track2/model_6998_jit.pt"
A1=${VT_LAT:-"c=3.4:3.9,k=1,j=leg,ax=y,y=0.1:0.2,ycap=0.6"}
A2=${VT_TURN:-"c=3.5:4.1,y=0.2:0.4,kh=1,ks=1,kw=1,kb=1,bm=0,kp=0.3,ksy=0.2,a=3.0,cc0=7.0,cc1=5.3,w0=0.2,w1=0.45"}
A3=${VT_CARRY:-"y=0.2:0.4,x=0.3:0.8,xo=3.3:3.8,vmax=3.3,cres=0.4,gr=1.0,kb=1,kcw=0.82,kcy=0.85"}
A4=${VT_TOP:-"c0=6.0,c1=6.5,ct=7.0"}
cd "D:/inter iit/collab/tools"
for s in "" _1 _2 _3; do mkdir -p "$G/$N$s"; cp "$M/deploy.yaml" "$G/$N$s/deploy.yaml"; done
"$PY" -W ignore deltalat.py "$M/final.pt" "$DONOR" "$G/${N}_1/final.pt" "$A1" | tail -1
"$PY" -W ignore bturn.py "$G/${N}_1/final.pt" "$G/${N}_2/final.pt" "$A2" | tail -1
"$PY" -W ignore gshift.py "$G/${N}_2/final.pt" "$G/${N}_3/final.pt" "$A3" | tail -1
"$PY" -W ignore topmap.py "$G/${N}_3/final.pt" "$G/$N/final.pt" "$A4" | tail -1
printf '%s\n' "lat   $A1" "turn  $A2" "carry $A3" "top   $A4" > "$G/$N/teacher_args.txt"
"$PY" -W ignore teacher_eq.py "$M/final.pt" "$G/$N/final.pt"
