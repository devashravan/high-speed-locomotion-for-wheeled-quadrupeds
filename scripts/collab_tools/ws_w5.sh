#!/usr/bin/env bash
# Wrapper batch w5 (speed inside the limits): the front-thigh shift gave 6.22-6.25 m/s but brought the wheels closer
# (gap 244-252 / 164-184 mm) and self-collided at 30 ms. Here it is combined with a LARGER rear shift (rear wheels
# further back) to keep the same-side distance >= the base (262.0 / 187.1). Wheel cap 90 %, fade from 38 rad/s.
# offsets = rear thigh, rear calf, front thigh, front calf (rad), gated 5 -> 6 m/s.
cd "D:/inter iit/collab/tools"
B="0.10:wheels:38.0:0"
XT_JOBS=${XT_JOBS:-8} bash wsearch.sh w5 \
  f2r7c8:$B:0.07,-0.08,0.02,0:5.0,6.0 \
  f3r8c8:$B:0.08,-0.08,0.03,0:5.0,6.0 \
  f3r9c8:$B:0.09,-0.08,0.03,0:5.0,6.0 \
  f5r9c8:$B:0.09,-0.08,0.05,0:5.0,6.0 \
  f3c3r8c8:$B:0.08,-0.08,0.03,-0.03:5.0,6.0 \
  f5c5r9c8:$B:0.09,-0.08,0.05,-0.05:5.0,6.0 \
  f3r8c10:$B:0.08,-0.10,0.03,0:5.0,6.0 \
  f4r10c10:$B:0.10,-0.10,0.04,0:5.0,6.0
